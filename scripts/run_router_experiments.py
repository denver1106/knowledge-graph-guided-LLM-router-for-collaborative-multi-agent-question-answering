#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Steps 5-6 of docs/QUY_TRINH_CHUNG.md for one dataset in one command, from the answer cache only.

For every config (main router + ablations A2-A4) and seed: train with scripts/train_router.py,
then sweep K = 1..A on the best checkpoint, choose K on VAL and report TEST at that K and at K = A.
Adds the heuristic baselines and ablation A1 from the same cache, then writes results.md / results.json
with mean ± std over seeds.

The K sweep computes the router distribution once per question and votes for every K from it, which
gives the same numbers as `train_router.py --eval_only` without 24 passes over the graphs.

Usage:
  python scripts/run_router_experiments.py --dataset newsqa --data_dir data/newsqa \
      --cache cache/answers_*.jsonl --out_root runs/newsqa --device cuda
"""

import os
import re
import sys
import json
import glob
import argparse
import statistics
import subprocess

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import torch
import torch.nn.functional as F

from agentrouter_train import RouterGNN
from agentrouter_train.io_utils import load_pyg, drop_edge_relations
from agentrouter_train.text_utils import exact_match, f1_score
from compute_baselines import load_cache, collect, weighted_vote, mean, pct

SCRIPTS = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.dirname(SCRIPTS)

# name -> extra train_router.py arguments (section 9 of the protocol)
CONFIGS = {
    "main": [],
    "A2": ["--layers", "0"],
    "A3": ["--drop_edges", "manages", "managed_by"],
    "A4": ["--loss", "ce"],
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotpotqa", "2wiki", "newsqa", "triviaqa"])
    ap.add_argument("--data_dir", required=True, help="Folder with {train,val,test}_pyg.pt and _json")
    ap.add_argument("--cache", nargs="+", required=True, help="answers_*.jsonl files (globs allowed)")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hid_dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--allow_missing", action="store_true",
                    help="Run even if some (question, agent) pairs are not cached (pilot/debug only)")
    return ap.parse_args()


def merge_caches(patterns, dst):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"[Error] no cache files match {patterns}")
    seen = set()
    with open(dst, "w", encoding="utf-8") as out:
        for fp in files:
            for line in open(fp, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                key = (rec.get("qid_md5"), rec.get("agent_id"))
                if key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return files, len(seen)


def vocab_from_roles(path):
    norm = lambda s: re.sub(r"[\s\-]+", "_", (s or "").strip().lower())
    bbs, roles = set(), set()
    for a in json.load(open(path, encoding="utf-8")):
        m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(a.get("id", "")))
        if m:
            bbs.add(norm(m.group(1)))
            roles.add(norm(m.group(2)))
    return sorted(bbs), sorted(roles)


@torch.no_grad()
def router_probs(ckpt_path, graphs, roles_path):
    """Rebuild the model exactly as train_router.py does and return softmax(logits) per graph."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    bb_vocab, role_vocab = vocab_from_roles(roles_path)
    model = RouterGNN(
        in_dim=int(graphs[0]["question"].x.size(-1)), hid_dim=a["hid_dim"], num_layers=a["layers"],
        metadata=ck["metadata"], bb_vocab=bb_vocab, role_vocab=role_vocab,
        type_label_smoothing=a.get("type_label_smoothing", 0.05),
        use_instance_norm=bool(a.get("use_instance_norm", 1)), dataset_name=a.get("dataset"),
    )
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    graphs = drop_edge_relations(graphs, a.get("drop_edges") or [])
    return [F.softmax(model(g)["logits"], dim=-1).tolist() for g in graphs], ck.get("epoch")


def sweep(agents, probs, golds, answers):
    """EM/F1 of the router's weighted vote for every K, with the same stable top-K as AgentTrainer."""
    A = len(agents)
    out = {}
    for k in range(1, A + 1):
        em = f1 = 0.0
        for p, gold, ans in zip(probs, golds, answers):
            idx = sorted(range(A), key=lambda i: (-p[i], i))[:k]
            pred = weighted_vote({agents[i]: ans[agents[i]] for i in idx}, {agents[i]: p[i] for i in idx})
            em += exact_match(pred, gold)
            f1 += f1_score(pred, gold)
        out[k] = (em / max(len(golds), 1), f1 / max(len(golds), 1))
    return out


def fmt(xs):
    xs = [100 * x for x in xs]
    if len(xs) == 1:
        return f"{xs[0]:.2f}"
    return f"{statistics.mean(xs):.2f} ± {statistics.stdev(xs):.2f}"


def main():
    args = parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    D = args.data_dir
    roles = os.path.join(ROOT, "prompts", "roles.json")
    merged = os.path.join(args.out_root, "agent_answers_cache.jsonl")
    files, n_pairs = merge_caches(args.cache, merged)
    print(f"[cache] {n_pairs} (question, agent) pairs from {len(files)} file(s)")

    cache = load_cache(merged)
    agents, va_gold, va_ans, va_miss = collect(f"{D}/val_pyg.pt", cache)
    _, te_gold, te_ans, te_miss = collect(f"{D}/test_pyg.pt", cache)
    _, _, _, tr_miss = collect(f"{D}/train_pyg.pt", cache)
    if (tr_miss or va_miss or te_miss) and not args.allow_missing:
        raise SystemExit(f"[Error] missing cache entries: train={tr_miss} val={va_miss} test={te_miss}")
    allow = ["--allow_missing"] if args.allow_missing else []

    # Baselines and A1 (no training)
    py = sys.executable
    subprocess.run([py, f"{SCRIPTS}/compute_baselines.py", "--val_pt_path", f"{D}/val_pyg.pt",
                    "--test_pt_path", f"{D}/test_pyg.pt", "--cache_path", merged,
                    "--out_json", f"{args.out_root}/baselines.json", *allow], check=True)
    subprocess.run([py, f"{SCRIPTS}/ablation_fixed_prior.py", "--train_pt_path", f"{D}/train_pyg.pt",
                    "--val_pt_path", f"{D}/val_pyg.pt", "--test_pt_path", f"{D}/test_pyg.pt",
                    "--cache_path", merged, "--out_json", f"{args.out_root}/ablation_a1.json", *allow], check=True)

    val_graphs, test_graphs = load_pyg(f"{D}/val_pyg.pt"), load_pyg(f"{D}/test_pyg.pt")
    runs = {}
    for cfg in args.configs:
        for seed in args.seeds:
            out = os.path.join(args.out_root, f"{cfg}_s{seed}")
            os.makedirs(out, exist_ok=True)
            ckpt = os.path.join(out, "router.ckpt.pt")
            if not os.path.exists(ckpt):
                # Trainer only reads the cache inside --out_dir
                if not os.path.exists(os.path.join(out, "agent_answers_cache.jsonl")):
                    with open(merged, "rb") as src, open(os.path.join(out, "agent_answers_cache.jsonl"), "wb") as dst:
                        dst.write(src.read())
                cmd = [py, "-u", f"{SCRIPTS}/train_router.py", "--dataset", args.dataset, "--out_dir", out,
                       "--resume", "", "--pt_path", f"{D}/train_pyg.pt", "--json_dir", f"{D}/train_json",
                       "--val_pt_path", f"{D}/val_pyg.pt", "--val_json_dir", f"{D}/val_json",
                       "--test_pt_path", f"{D}/test_pyg.pt", "--test_json_dir", f"{D}/test_json",
                       "--epochs", str(args.epochs), "--hid_dim", str(args.hid_dim), "--layers", str(args.layers),
                       "--lr", str(args.lr), "--shuffle", "--device", args.device, "--use_llm", "0",
                       "--eval_allow_llm", "0", "--topk_eval", "24", "--seed", str(seed), *CONFIGS[cfg]]
                print(f"[train] {cfg} seed={seed}", flush=True)
                with open(os.path.join(out, "train.log"), "w", encoding="utf-8") as log:
                    rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
                if rc != 0 or not os.path.exists(ckpt):
                    raise SystemExit(f"[Error] training failed for {cfg} seed={seed}; see {out}/train.log")
            pv, epoch = router_probs(ckpt, [g for g in val_graphs], roles)
            pt, _ = router_probs(ckpt, [g for g in test_graphs], roles)
            v, t = sweep(agents, pv, va_gold, va_ans), sweep(agents, pt, te_gold, te_ans)
            k = max(v, key=lambda kk: (v[kk][1], v[kk][0], -kk))
            runs[(cfg, seed)] = {"best_epoch": epoch, "k_val": k, "val_f1_at_k": v[k][1],
                                 "test_at_k": t[k], "test_at_all": t[len(agents)], "test_curve": t}
            print(f"[eval] {cfg} seed={seed} epoch={epoch} K(val)={k} test F1={100 * t[k][1]:.2f} "
                  f"EM={100 * t[k][0]:.2f} | K={len(agents)} F1={100 * t[len(agents)][1]:.2f}", flush=True)
            # reload graphs: drop_edge_relations edits them in place
            val_graphs, test_graphs = load_pyg(f"{D}/val_pyg.pt"), load_pyg(f"{D}/test_pyg.pt")

    base = json.load(open(f"{args.out_root}/baselines.json", encoding="utf-8"))
    a1 = json.load(open(f"{args.out_root}/ablation_a1.json", encoding="utf-8"))
    A = len(agents)
    rows = [f"| {name} | {v['F1']:.2f} | {v['EM']:.2f} |" for name, v in base["test"].items()]
    k_a1 = a1["k_selected_on_val"]
    a1_k, a1_all = a1["test"][f"K={k_a1}"], a1["test"][f"K={len(agents)}"]
    rows.append(f"| A1 fixed prior, K={k_a1} (val) | {a1_k['F1']:.2f} | {a1_k['EM']:.2f} |")
    rows.append(f"| A1 fixed prior, K={len(agents)} | {a1_all['F1']:.2f} | {a1_all['EM']:.2f} |")
    label = {"main": "AgentRouter", "A2": "A2 no message passing", "A3": "A3 no agent→entity edges", "A4": "A4 CE loss"}
    for cfg in args.configs:
        rs = [runs[(cfg, s)] for s in args.seeds]
        ks = ",".join(str(r["k_val"]) for r in rs)
        rows.append(f"| {label[cfg]}, K chosen on val ({ks}) | {fmt([r['test_at_k'][1] for r in rs])} | "
                    f"{fmt([r['test_at_k'][0] for r in rs])} |")
        rows.append(f"| {label[cfg]}, K={A} | {fmt([r['test_at_all'][1] for r in rs])} | "
                    f"{fmt([r['test_at_all'][0] for r in rs])} |")
    md = (f"# {args.dataset} — test results ({len(te_gold)} questions, {A} agents, seeds {args.seeds})\n\n"
          f"Cache: {n_pairs} pairs from {', '.join(os.path.basename(f) for f in files)}. "
          f"Best LLM = {base['selected_on_val']['best_llm']}, best agent = {base['selected_on_val']['best_agent']} (chosen on val).\n\n"
          "| Method | F1 | EM |\n| --- | --- | --- |\n" + "\n".join(rows) + "\n")
    open(f"{args.out_root}/results.md", "w", encoding="utf-8").write(md)
    json.dump({f"{c}_s{s}": {kk: (vv if kk != "test_curve" else {k: list(x) for k, x in vv.items()})
                             for kk, vv in r.items()} for (c, s), r in runs.items()},
              open(f"{args.out_root}/results.json", "w", encoding="utf-8"), indent=2)
    print(md)


if __name__ == "__main__":
    main()
