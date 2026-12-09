#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Precompute agent answers offline using vLLM (one backbone loaded at a time)
and write them into `agent_answers_cache.jsonl` compatible with AgentTrainer.py.

Usage example:
  python scripts/precompute_cache_vllm.py \
      --pt_paths data/2wiki_train_pyg.pt data/2wiki_val_pyg.pt data/2wiki_test_pyg.pt \
      --json_dirs data/2wiki_train_json data/2wiki_val_json data/2wiki_test_json \
      --agents_cfg prompts/roles.json \
      --cache_path runs/2wiki_router/agent_answers_cache.jsonl \
      --only_backbones BACKBONE::qwen2p5_7b_turbo
"""

import os
import sys
import gc
import re
import json
import hashlib
import argparse
from collections import defaultdict
from typing import Dict, Any, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from tqdm import tqdm

from agentrouter_train.io_utils import load_pyg, find_json_by_question, read_json, truncate


DEFAULT_HF_MODEL_MAP: Dict[str, str] = {
    "BACKBONE::qwen2p5_7b_turbo": "Qwen/Qwen2.5-7B-Instruct",
    "BACKBONE::llama3_8b_lite": "meta-llama/Meta-Llama-3-8B-Instruct",
    "BACKBONE::gpt_oss_20b": "openai/gpt-oss-20b",
    # Official NeuralMagic/vLLM 4-bit compressed-tensors (~25 GB VRAM; fits A100 40GB & H100 80GB cleanly)
    "BACKBONE::mixtral_8x7b": "nm-testing/Mixtral-8x7B-Instruct-v0.1-W4A16-quantized",
}


def qid_md5(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]


def canon_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def limit_words(s: str, max_words: int) -> str:
    toks = s.split()
    if max_words > 0 and len(toks) > max_words:
        toks = toks[:max_words]
    return " ".join(toks)


def unwrap_answer_text(txt: str, allow_raw_fallback: bool = True) -> str:
    s = (txt or "").strip()
    if not s:
        return s
    # Remove reasoning/channel tags if emitted by reasoning models (e.g., gpt-oss / deepseek)
    s_clean = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    if "assistantfinal" in s_clean:
        s_clean = s_clean.split("assistantfinal")[-1].strip()
    target = s_clean or s

    # Extract embedded JSON object if present (prefer the last {...} block)
    matches = re.findall(r"\{[^{}]*\}", target, flags=re.S)
    for frag in reversed(matches):
        try:
            obj = json.loads(frag)
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                return obj["answer"].strip()
        except Exception:
            continue

    m = re.search(r"\{.*\}", target, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                return obj["answer"].strip()
        except Exception:
            pass

    try:
        maybe = json.loads(target)
        if isinstance(maybe, dict) and isinstance(maybe.get("answer"), str):
            return maybe["answer"].strip()
    except Exception:
        pass
    return target if allow_raw_fallback else ""


def clean_answer(
    raw_txt: str,
    max_answer_words: int = 20,
    finish_reason: Optional[str] = None,
    is_oss: bool = False,
) -> str:
    # For reasoning models (e.g. gpt-oss) truncated mid-thought before 'assistantfinal',
    # avoid falling back to the first N words of raw chain-of-thought reasoning.
    truncated_mid_reasoning = (
        bool(is_oss)
        and (finish_reason == "length")
        and ("assistantfinal" not in (raw_txt or ""))
    )
    ans = unwrap_answer_text(raw_txt, allow_raw_fallback=(not truncated_mid_reasoning))
    ans = canon_text(ans).strip().strip('"').strip("'").strip()
    ans = limit_words(ans, max_answer_words)
    return ans if ans else "No answer"


def build_messages(
    agent_role: str,
    agent_prompt: str,
    question: str,
    context: str,
    max_answer_words: int = 20,
    merge_system_into_user: bool = False,
) -> List[Dict[str, str]]:
    """
    Build system/user messages matching agentrouter_train/llm.py.
    Some models (e.g., Mixtral-8x7B-Instruct-v0.1) do not support a separate 'system'
    role in their chat template; set merge_system_into_user=True for them.
    """
    system_prompt = (
        "You are a QA agent."
        f"Your role is: {agent_role}."
        f"Your way of thinking and acting is as follows: {agent_prompt}."
        " Given a question and context, output ONLY one JSON object:\n"
        '{"answer": "<short factual answer>"}\n'
        "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
        "- NEVER explain. NEVER return empty. No sentences or verbs."
        f"- Keep the answer <= {max_answer_words} words.\n"
        "Here are the rules you must **STRICTLY** follow:"
        "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
        "2. If the question is yes/no, respond strictly with yes or no only."
        "3. For year ranges, never use hyphens; instead, use \"from XXXX to YYYY\" or \"XXXX until YYYY\"."
        "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
        "5. One way or another, you must return your best guess, and the final answer must be one JSON object {\"answer\": \"<short factual answer>\"}."
        "6. You MUST NOT output any of: unknown, N/A, none, null, or placeholders. If uncertain, choose the single best-supported entity from the context."
    )

    user_prompt = (
        "Please act as Role A and answer the question based on the context."
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Return ONLY one JSON object with the key 'answer'."
        "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
        "Do NOT output unknown/N/A/none/null or any placeholder; if uncertain, pick the best-supported entity from the context."
    )

    if merge_system_into_user:
        return [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def load_existing_cache(cache_path: str) -> set:
    seen = set()
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    seen.add(f"{rec['qid_md5']}::{rec['agent_id']}")
                except Exception:
                    continue
    return seen


def collect_unique_questions(
    pt_paths: List[str], json_dirs: List[str]
) -> Dict[str, Dict[str, str]]:
    """
    Return {q_md5: {"question": q_text, "context": truncated_context}} across all splits.
    """
    if len(pt_paths) != len(json_dirs):
        raise ValueError("--pt_paths and --json_dirs must have the same number of entries.")

    samples: Dict[str, Dict[str, str]] = {}
    for pt_path, json_dir in zip(pt_paths, json_dirs):
        if not os.path.exists(pt_path):
            print(f"[Warn] Skipping missing pt_path: {pt_path}")
            continue
        graphs = load_pyg(pt_path)
        for data in graphs:
            q_text = getattr(data, "question_text", None)
            if not isinstance(q_text, str) or not q_text.strip():
                continue
            md = qid_md5(q_text)
            if md in samples:
                continue
            jpath = find_json_by_question(json_dir, q_text)
            if not jpath:
                continue
            gjson = read_json(jpath)
            ctx = truncate(gjson.get("context", ""))
            samples[md] = {"question": q_text, "context": ctx}
    return samples


def resolve_vllm_kwargs(
    backbone_id: str,
    hf_model: str,
    mixtral_quant: str,
    gpu_memory_utilization: float,
    max_model_len: int,
    tensor_parallel_size: int,
    dtype: str = "auto",
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": hf_model,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "tensor_parallel_size": tensor_parallel_size,
        "trust_remote_code": True,
    }

    model_lc = hf_model.lower()
    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)

    if "mixtral" in backbone_id.lower() or "mixtral" in model_lc:
        # Enforce eager mode for quantized Mixtral MoE to avoid CUDA graph silent NaN/empty outputs
        kwargs["enforce_eager"] = True
        q = (mixtral_quant or "auto").lower()
        if q == "auto":
            if "w4a16" in model_lc or "compressed" in model_lc:
                # Let vLLM auto-detect compressed-tensors from config.json
                kwargs["dtype"] = "float16"
            elif "awq" in model_lc:
                # Marlin kernels need sm80+; plain AWQ kernels also run on Turing (T4, sm75)
                kwargs["quantization"] = "awq_marlin" if major >= 8 else "awq"
                kwargs["dtype"] = "float16"
            elif major >= 9:
                # H100 (Hopper, sm90): native FP8 (~48 GB VRAM)
                kwargs["quantization"] = "fp8"
            else:
                kwargs["dtype"] = "float16"
        elif q != "none":
            kwargs["quantization"] = q
            if q in ("awq", "awq_marlin", "gptq", "gptq_marlin", "compressed-tensors"):
                kwargs["dtype"] = "float16"
    elif "gpt-oss" in model_lc:
        # Native MXFP4 weights; let vLLM auto-select dtype/quantization
        pass
    else:
        kwargs["dtype"] = "bfloat16"

    if dtype != "auto":
        kwargs["dtype"] = dtype
    elif 0 < major < 8 and kwargs.get("dtype", "bfloat16") == "bfloat16":
        # Pre-Ampere GPUs (T4 sm75, V100 sm70) have no bf16 support: run in fp16
        kwargs["dtype"] = "float16"

    return kwargs


def purge_backbones_from_cache(cache_path: str, backbones: List[str]) -> int:
    """Remove all cache entries belonging to the given backbone IDs while preserving others."""
    if not os.path.exists(cache_path) or not backbones:
        return 0
    prefixes = tuple(f"{bb}::AGENT::" for bb in backbones)
    kept_lines: List[str] = []
    removed = 0
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                aid = str(rec.get("agent_id", ""))
                if aid.startswith(prefixes):
                    removed += 1
                    continue
            except Exception:
                pass
            kept_lines.append(line)
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.writelines(kept_lines)
    os.replace(tmp_path, cache_path)
    return removed


def cleanup_vllm(llm):
    try:
        from vllm.distributed.parallel_state import (
            destroy_model_parallel,
            destroy_distributed_environment,
        )
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt_paths", nargs="+", required=True, help="List of .pt graph files (train/val/test)")
    ap.add_argument("--json_dirs", nargs="+", required=True, help="Matching list of JSON graph directories")
    ap.add_argument("--agents_cfg", type=str, default="prompts/roles.json")
    ap.add_argument("--cache_path", type=str, required=True, help="Output path for agent_answers_cache.jsonl")
    ap.add_argument(
        "--only_backbones",
        nargs="*",
        default=None,
        help="Optional subset of backbone IDs to run (e.g., BACKBONE::qwen2p5_7b_turbo)",
    )
    ap.add_argument(
        "--model_map_json",
        type=str,
        default="",
        help="Optional JSON string or path overriding backbone_id -> HuggingFace model name",
    )
    ap.add_argument(
        "--mixtral_quant",
        type=str,
        default="auto",
        choices=["auto", "compressed-tensors", "fp8", "awq", "awq_marlin", "gptq", "gptq_marlin", "none"],
        help="Quantization for Mixtral-8x7B ('auto' detects W4A16/AWQ/FP8 automatically)",
    )
    ap.add_argument(
        "--purge_backbones",
        nargs="*",
        default=None,
        help="Optional backbone IDs to delete from cache before running inference (e.g., to recompute a failed model)",
    )
    ap.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (0.2 per paper Appendix B.3)")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_tokens_oss", type=int, default=4096, help="Higher token budget for reasoning models like gpt-oss-20b")
    ap.add_argument("--max_answer_words", type=int, default=20)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16"],
        help="Override model dtype ('auto' uses bf16, or fp16 on GPUs without bf16 such as T4)",
    )
    ap.add_argument("--batch_size", type=int, default=64, help="Number of prompts flushed to cache per chunk")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)

    # Load model map overrides if supplied
    model_map = dict(DEFAULT_HF_MODEL_MAP)
    if args.model_map_json:
        if os.path.isfile(args.model_map_json):
            with open(args.model_map_json, "r", encoding="utf-8") as f:
                model_map.update(json.load(f))
        else:
            model_map.update(json.loads(args.model_map_json))

    # Load agents grouped by backbone
    with open(args.agents_cfg, "r", encoding="utf-8") as f:
        agents = json.load(f)

    by_backbone: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ag in agents:
        bb = ag.get("backbone_id", "")
        if bb:
            by_backbone[bb].append(ag)

    if args.purge_backbones:
        n_removed = purge_backbones_from_cache(args.cache_path, args.purge_backbones)
        print(f"[Purge] Removed {n_removed} cached entries for {args.purge_backbones} from {args.cache_path}")

    target_backbones = args.only_backbones if args.only_backbones else list(by_backbone.keys())
    samples = collect_unique_questions(args.pt_paths, args.json_dirs)
    seen = load_existing_cache(args.cache_path)

    print(f"[Info] Loaded {len(samples)} unique questions across {len(args.pt_paths)} split(s).")
    print(f"[Info] Existing cache entries: {len(seen)} ({args.cache_path})")
    print(f"[Info] Target backbones: {target_backbones}")

    from vllm import LLM, SamplingParams

    for bb in target_backbones:
        if bb not in by_backbone:
            print(f"[Warn] Backbone '{bb}' not found in {args.agents_cfg}; skipping.")
            continue

        bb_agents = by_backbone[bb]
        hf_model = model_map.get(bb)
        if not hf_model:
            raise ValueError(f"No HuggingFace model mapped for backbone '{bb}'.")

        # Collect only uncached (question, agent) pairs for this backbone
        merge_sys = "mixtral" in hf_model.lower()
        pending: List[Tuple[str, str, List[Dict[str, str]]]] = []
        for md, qinfo in samples.items():
            for ag in bb_agents:
                aid = ag["id"]
                if f"{md}::{aid}" in seen:
                    continue
                msgs = build_messages(
                    agent_role=ag.get("role", aid),
                    agent_prompt=ag.get("prompt", ""),
                    question=qinfo["question"],
                    context=qinfo["context"],
                    max_answer_words=args.max_answer_words,
                    merge_system_into_user=merge_sys,
                )
                pending.append((md, aid, msgs))

        if not pending:
            print(f"[Skip] {bb}: all {len(samples) * len(bb_agents)} pairs already cached.")
            continue

        print(f"\n========== Loading {bb} -> {hf_model} ({len(pending)} prompts) ==========")
        llm_kwargs = resolve_vllm_kwargs(
            backbone_id=bb,
            hf_model=hf_model,
            mixtral_quant=args.mixtral_quant,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
        )
        print(f"[vLLM] Init kwargs: {llm_kwargs}")
        llm = LLM(**llm_kwargs)

        is_oss = "gpt-oss" in hf_model.lower()
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=(args.max_tokens_oss if is_oss else args.max_tokens),
        )

        # Sanity check on 1 prompt before running thousands of inferences
        sanity_msgs = build_messages(
            agent_role="raw",
            agent_prompt="Answer the question briefly.",
            question="What is the capital of France?",
            context="Paris is the capital and most populous city of France.",
            max_answer_words=10,
            merge_system_into_user=merge_sys,
        )
        sanity_out = llm.chat(messages=[sanity_msgs], sampling_params=sampling_params, use_tqdm=False)
        sanity_first = sanity_out[0].outputs[0] if (sanity_out and sanity_out[0].outputs) else None
        sanity_raw = (sanity_first.text or "").strip() if sanity_first else ""
        sanity_fr = getattr(sanity_first, "finish_reason", None) if sanity_first else None
        sanity_ans = clean_answer(sanity_raw, max_answer_words=10, finish_reason=sanity_fr, is_oss=is_oss)
        print(f"[SanityCheck] {bb} finish_reason={sanity_fr!r} raw={sanity_raw[:160]!r} -> cleaned={sanity_ans!r}")
        if not sanity_raw or sanity_ans.lower() == "no answer":
            cleanup_vllm(llm)
            raise RuntimeError(
                f"Sanity check FAILED for {bb} ({hf_model}): got empty/'No answer' output (raw={sanity_raw!r}). "
                f"Aborting before writing bad entries to cache."
            )

        # Process in chunks so cache is continuously flushed to disk
        truncated_count = 0
        pbar = tqdm(total=len(pending), desc=f"Infer[{bb}]", unit="prompt")
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start : start + args.batch_size]
            conv_batch = [item[2] for item in chunk]
            outputs = llm.chat(messages=conv_batch, sampling_params=sampling_params, use_tqdm=False)

            with open(args.cache_path, "a", encoding="utf-8") as f:
                for (md, aid, _), out in zip(chunk, outputs):
                    first = out.outputs[0] if out.outputs else None
                    raw_txt = (first.text or "").strip() if first else ""
                    fr = getattr(first, "finish_reason", None) if first else None
                    if fr == "length":
                        truncated_count += 1
                    ans = clean_answer(
                        raw_txt,
                        max_answer_words=args.max_answer_words,
                        finish_reason=fr,
                        is_oss=is_oss,
                    )
                    rec = {"qid_md5": md, "agent_id": aid, "answer": ans}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seen.add(f"{md}::{aid}")

            pbar.update(len(chunk))
        pbar.close()

        trunc_pct = truncated_count / max(len(pending), 1) * 100.0
        print(f"[Stats] {bb}: finish_reason=='length' (truncated) = {truncated_count}/{len(pending)} ({trunc_pct:.2f}%)")
        print(f"[OK] Finished {bb}. Unloading model...")
        cleanup_vllm(llm)

    print(f"\n[DONE] Cache ready at: {args.cache_path} (total entries: {len(seen)})")


if __name__ == "__main__":
    main()
