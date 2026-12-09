#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compute the heuristic baselines of the paper's Table 2 from the agent answer cache
(no LLM calls): Average, Majority vote, Best LLM, Best agent, Oracle.

Best LLM / Best agent are selected on VAL and reported on TEST, so no choice is made
by looking at test results. Metrics and voting match AgentTrainer.py.

Usage:
  python scripts/compute_baselines.py \
      --val_pt_path  data/newsqa/val_pyg.pt \
      --test_pt_path data/newsqa/test_pyg.pt \
      --cache_path   runs/newsqa_router/agent_answers_cache.jsonl \
      --out_json     runs/newsqa_router/baselines.json
"""

import os
import re
import sys
import json
import hashlib
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.io_utils import load_pyg
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score


def qid_md5(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]


def load_cache(path: str) -> Dict[str, str]:
    cache = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                cache[f"{rec['qid_md5']}::{rec['agent_id']}"] = rec.get("answer", "")
            except Exception:
                continue
    return cache


def backbone_of(agent_id: str) -> str:
    m = re.match(r"^BACKBONE::(.+?)::AGENT::", agent_id or "")
    return m.group(1) if m else "<UNK_BB>"


def weighted_vote(agent_answers: Dict[str, str], weights: Dict[str, float]) -> str:
    """Same rule as Trainer._aggregate_answers: sum weights per canonical answer,
    return the most frequent raw form of the winning bucket."""
    buckets = defaultdict(float)
    raw_map = defaultdict(list)
    for ag, ans in agent_answers.items():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        buckets[key] += float(weights.get(ag, 0.0))
        raw_map[key].append(ans)
    if not buckets:
        return ""
    best_key = max(buckets.items(), key=lambda x: x[1])[0]
    return Counter(raw_map[best_key]).most_common(1)[0][0]


def collect(pt_path: str, cache: Dict[str, str]) -> Tuple[List[str], List[str], List[Dict[str, str]], int]:
    """Return (agent_ids, golds, per-question answers, number of missing cache entries)."""
    graphs = load_pyg(pt_path)
    agents: List[str] = []
    golds, answers, missing = [], [], 0
    for g in graphs:
        names = [str(x) for x in (getattr(g, "agent_names", []) or [])]
        if not agents:
            agents = names
        q, gold = getattr(g, "question_text", None), getattr(g, "answer_text", None)
        if not isinstance(q, str) or not isinstance(gold, str):
            continue
        md = qid_md5(q)
        row = {}
        for ag in agents:
            key = f"{md}::{ag}"
            if key not in cache:
                missing += 1
            row[ag] = cache.get(key, "")
        golds.append(gold)
        answers.append(row)
    return agents, golds, answers, missing


def scores(agents, golds, answers):
    """Per-agent mean EM/F1 and the per-question matrices."""
    em = {ag: [exact_match(a[ag], g) for a, g in zip(answers, golds)] for ag in agents}
    f1 = {ag: [f1_score(a[ag], g) for a, g in zip(answers, golds)] for ag in agents}
    return em, f1


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / max(len(xs), 1)


def pct(x: float) -> float:
    return round(100.0 * x, 2)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_pt_path", type=str, required=True)
    ap.add_argument("--test_pt_path", type=str, required=True)
    ap.add_argument("--cache_path", type=str, required=True)
    ap.add_argument("--out_json", type=str, default="", help="Optional path to save results as JSON")
    ap.add_argument("--allow_missing", action="store_true",
                    help="Score missing cache entries as empty answers instead of aborting")
    return ap.parse_args()


def main():
    args = parse_args()
    cache = load_cache(args.cache_path)

    agents, val_gold, val_ans, val_miss = collect(args.val_pt_path, cache)
    t_agents, test_gold, test_ans, test_miss = collect(args.test_pt_path, cache)
    if agents != t_agents:
        raise ValueError("val and test graphs list different agents")
    if (val_miss or test_miss) and not args.allow_missing:
        raise SystemExit(f"[Error] missing cache entries: val={val_miss}, test={test_miss}. "
                         f"Finish the cache or pass --allow_missing.")

    val_em, val_f1 = scores(agents, val_gold, val_ans)
    test_em, test_f1 = scores(agents, test_gold, test_ans)

    # Selection on VAL
    best_agent = max(agents, key=lambda ag: (mean(val_f1[ag]), mean(val_em[ag])))
    by_bb = defaultdict(list)
    for ag in agents:
        by_bb[backbone_of(ag)].append(ag)
    best_bb = max(by_bb, key=lambda bb: mean(mean(val_f1[ag]) for ag in by_bb[bb]))

    # Reported on TEST
    n = len(test_gold)
    votes = [weighted_vote(a, {ag: 1.0 for ag in agents}) for a in test_ans]
    results = {
        "Average": (mean(mean(test_em[ag]) for ag in agents), mean(mean(test_f1[ag]) for ag in agents)),
        "Majority vote": (mean(exact_match(v, g) for v, g in zip(votes, test_gold)),
                          mean(f1_score(v, g) for v, g in zip(votes, test_gold))),
        "Best LLM": (mean(mean(test_em[ag]) for ag in by_bb[best_bb]),
                     mean(mean(test_f1[ag]) for ag in by_bb[best_bb])),
        "Best agent": (mean(test_em[best_agent]), mean(test_f1[best_agent])),
        "Oracle": (mean(max(test_em[ag][i] for ag in agents) for i in range(n)),
                   mean(max(test_f1[ag][i] for ag in agents) for i in range(n))),
    }

    print(f"[Baselines] test questions={n} | agents={len(agents)} | "
          f"missing val={val_miss} test={test_miss}")
    print(f"[Select on val] best LLM = {best_bb} | best agent = {best_agent}")
    print("| Method | F1 | EM |\n| --- | --- | --- |")
    for name, (em, f1) in results.items():
        print(f"| {name} | {pct(f1):.2f} | {pct(em):.2f} |")

    if args.out_json:
        out = {
            "n_test": n,
            "selected_on_val": {"best_llm": best_bb, "best_agent": best_agent},
            "test": {k: {"EM": pct(em), "F1": pct(f1)} for k, (em, f1) in results.items()},
            "per_agent": {ag: {"val_F1": pct(mean(val_f1[ag])), "test_EM": pct(mean(test_em[ag])),
                               "test_F1": pct(mean(test_f1[ag]))} for ag in agents},
            "missing": {"val": val_miss, "test": test_miss},
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
