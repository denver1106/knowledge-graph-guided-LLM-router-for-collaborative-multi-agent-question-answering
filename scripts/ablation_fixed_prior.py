#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ablation A1 (docs/QUY_TRINH_CHUNG.md, section 9): one fixed weight per agent for every question.

Weights = softmax(mean train F1 / tau), the same tau as the router's soft targets, so the only
difference from AgentRouter is that the weights do not depend on the question. Evaluation follows
the router: stable top-K by weight, weighted vote, K chosen on VAL, reported on TEST.
If AgentRouter does not beat this, its gain comes from a dataset-level prior, not from routing.

Usage:
  python scripts/ablation_fixed_prior.py \
      --train_pt_path data/newsqa/train_pyg.pt --val_pt_path data/newsqa/val_pyg.pt \
      --test_pt_path data/newsqa/test_pyg.pt --cache_path runs/newsqa_router/agent_answers_cache.jsonl \
      --out_json runs/newsqa_router/ablation_a1.json
"""

import os
import sys
import json
import math
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from agentrouter_train.text_utils import exact_match, f1_score
from compute_baselines import load_cache, collect, weighted_vote, mean, pct


def evaluate(agents, weights, golds, answers, k):
    order = sorted(range(len(agents)), key=lambda i: (-weights[agents[i]], i))[:k]
    sel = [agents[i] for i in order]
    preds = [weighted_vote({ag: a[ag] for ag in sel}, {ag: weights[ag] for ag in sel}) for a in answers]
    return (mean(exact_match(p, g) for p, g in zip(preds, golds)),
            mean(f1_score(p, g) for p, g in zip(preds, golds)), sel)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt_path", type=str, required=True)
    ap.add_argument("--val_pt_path", type=str, required=True)
    ap.add_argument("--test_pt_path", type=str, required=True)
    ap.add_argument("--cache_path", type=str, required=True)
    ap.add_argument("--tau", type=float, default=0.25, help="Same as train_router.py --target_tau")
    ap.add_argument("--out_json", type=str, default="")
    ap.add_argument("--allow_missing", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cache = load_cache(args.cache_path)
    agents, tr_gold, tr_ans, tr_miss = collect(args.train_pt_path, cache)
    _, va_gold, va_ans, va_miss = collect(args.val_pt_path, cache)
    _, te_gold, te_ans, te_miss = collect(args.test_pt_path, cache)
    if (tr_miss or va_miss or te_miss) and not args.allow_missing:
        raise SystemExit(f"[Error] missing cache entries: train={tr_miss} val={va_miss} test={te_miss}. "
                         f"Finish the cache or pass --allow_missing.")

    # Fixed weights from TRAIN
    train_f1 = {ag: mean(f1_score(a[ag], g) for a, g in zip(tr_ans, tr_gold)) for ag in agents}
    z = [math.exp(train_f1[ag] / max(args.tau, 1e-6)) for ag in agents]
    weights = {ag: w / sum(z) for ag, w in zip(agents, z)}

    # K on VAL, report on TEST
    val_curve = {k: evaluate(agents, weights, va_gold, va_ans, k)[:2] for k in range(1, len(agents) + 1)}
    best_k = max(val_curve, key=lambda k: (val_curve[k][1], val_curve[k][0], -k))
    te_best = evaluate(agents, weights, te_gold, te_ans, best_k)
    te_all = evaluate(agents, weights, te_gold, te_ans, len(agents))

    print(f"[A1 fixed prior] tau={args.tau} | K chosen on val = {best_k} "
          f"(val F1={pct(val_curve[best_k][1]):.2f})")
    print("| Method | F1 | EM |\n| --- | --- | --- |")
    print(f"| A1 fixed prior, K={best_k} (val) | {pct(te_best[1]):.2f} | {pct(te_best[0]):.2f} |")
    print(f"| A1 fixed prior, K={len(agents)} | {pct(te_all[1]):.2f} | {pct(te_all[0]):.2f} |")

    if args.out_json:
        out = {
            "tau": args.tau, "k_selected_on_val": best_k,
            "test": {f"K={best_k}": {"EM": pct(te_best[0]), "F1": pct(te_best[1])},
                     f"K={len(agents)}": {"EM": pct(te_all[0]), "F1": pct(te_all[1])}},
            "val_curve": {k: {"EM": pct(em), "F1": pct(f1)} for k, (em, f1) in val_curve.items()},
            "weights": {ag: round(w, 6) for ag, w in sorted(weights.items(), key=lambda x: -x[1])},
            "selected_agents": te_best[2],
            "missing": {"train": tr_miss, "val": va_miss, "test": te_miss},
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
