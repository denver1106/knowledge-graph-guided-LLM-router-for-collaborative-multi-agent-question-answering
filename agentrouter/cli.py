"""python -m agentrouter {prepare,collect,train,eval,run} --preset tiny|dev|full [options]"""
from __future__ import annotations

import argparse, json, os, random

from .backends import AnswerCache, GeminiBackend, RateLimiter, SyntheticBackend, build_agents
from .data import HashEmbedder, STEmbedder, load_hotpotqa
from . import pipeline as P


QUOTES = chr(34) + chr(39)  # " and '


def load_dotenv(path=".env"):
    """Minimal .env reader (KEY=VALUE lines); real environment variables win. Values are never printed."""
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip(QUOTES)
                if v and not os.environ.get(k.strip()):
                    os.environ[k.strip()] = v


def load_samples(cfg, fresh=False):
    path = cfg.path("samples.json")
    if not fresh and os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    return {part: load_hotpotqa(*spec) for part, spec in P.PRESETS[cfg.preset].items()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agentrouter")
    ap.add_argument("stage", choices=["prepare", "collect", "train", "eval", "run"])
    ap.add_argument("--preset", choices=list(P.PRESETS), default="dev")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--backend", choices=["gemini", "synthetic"], default="gemini")
    ap.add_argument("--embedder", choices=["st", "hash"], default="st")
    ap.add_argument("--spacy", action="store_true", help="use spaCy en_core_web_sm for entities (else heuristic)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--rpm", type=int, default=30); ap.add_argument("--tpm", type=int, default=16000)
    ap.add_argument("--rpd", type=int, default=14400)
    ap.add_argument("--thinking-level", default="minimal", help="'' to omit")
    for k, t in dict(epochs=int, lr=float, hid_dim=int, layers=int, tau=float, topk=int, seed=int).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=t, default=None)
    ap.add_argument("--no-extra-kl", action="store_true")
    a = ap.parse_args(argv)
    load_dotenv()

    cfg = P.Config(preset=a.preset, cache_dir=a.cache_dir, out_dir=a.out_dir or f"runs/{a.preset}", max_calls=a.max_calls)
    for k in ("epochs", "lr", "hid_dim", "layers", "tau", "topk", "seed"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    cfg.extra_kl = not a.no_extra_kl
    agents = build_agents(cfg.roles_path, cfg.backbones, cfg.roles)
    st = a.stage

    if st in ("prepare", "run"):
        samples = load_samples(cfg, fresh=True)   # always re-slice: samples.json belongs to the last prepare
        embed = STEmbedder() if a.embedder == "st" else HashEmbedder()
        nlp = None
        if a.spacy:
            import spacy; nlp = spacy.load("en_core_web_sm")
        P.prepare(cfg, samples, agents, embed, nlp)
    if st in ("collect", "run"):
        samples = load_samples(cfg)
        cache = AnswerCache(cfg.path("answers.jsonl"))
        if a.backend == "synthetic":
            rng = random.Random(cfg.seed)
            gold = {s["question"]: s["answer"] for rows in samples.values() for s in rows}
            be = SyntheticBackend(gold, {x.id: rng.uniform(0.15, 0.9) for x in agents}, cache=cache, max_calls=cfg.max_calls)
        else:
            be = GeminiBackend(RateLimiter(a.rpm, a.tpm, a.rpd), a.thinking_level or None, cache=cache, max_calls=cfg.max_calls)
        P.collect(cfg, be, agents, samples, dry_run=a.dry_run)
        if a.dry_run and st == "run":
            return
    if st in ("train", "run"):
        P.train(cfg, agents)
    if st in ("eval", "run"):
        print(P.report(cfg, agents))


if __name__ == "__main__":
    main()
