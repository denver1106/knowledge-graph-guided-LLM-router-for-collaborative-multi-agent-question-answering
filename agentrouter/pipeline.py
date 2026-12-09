"""Stages: prepare (graphs) -> collect (LLM answers, cached) -> train (cached only) -> eval (report)."""
from __future__ import annotations

import json, os, random, time
from dataclasses import dataclass, field, asdict

import torch
from tqdm.auto import tqdm

from .backends import Agent, AnswerCache, Backend, CallBudgetExceeded, cache_key
from .data import agent_features, build_graph, retrofit_backbone_signal
from .losses import routing_loss, soft_targets
from .metrics import aggregate_answers, clean_answer, exact_match, f1_score, topk_indices
from .model import RouterGNN

PRESETS = {  # (split, start, end) per partition
    "tiny": dict(train=("train", 0, 5), val=("validation", 0, 5), test=("validation", 100, 105)),
    "small": dict(train=("train", 0, 40), val=("validation", 0, 10), test=("validation", 100, 120)),
    "dev": dict(train=("train", 0, 100), val=("validation", 0, 30), test=("validation", 100, 150)),
    "full": dict(train=("train", 0, 100), val=("validation", 0, 30), test=("validation", 100, 200)),
}


@dataclass
class Config:
    preset: str = "dev"
    cache_dir: str = "cache"
    out_dir: str = "runs/dev"
    backbones: dict = field(default_factory=lambda: {"gemma_31b": "gemma-4-31b-it", "gemma_26b_a4b": "gemma-4-26b-a4b-it"})
    roles: list = field(default_factory=lambda: ["raw", "cot", "sc", "mad", "react_reflect", "summary"])
    roles_path: str = "prompts/roles.json"
    types_path: str = "prompts/hotpotqa.json"
    hid_dim: int = 128
    layers: int = 2
    lr: float = 2e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    tau: float = 0.25
    eps: float = 1e-3
    extra_kl: bool = True
    topk: int = 3
    seed: int = 0
    max_calls: int | None = None

    def path(self, name):  return os.path.join(self.cache_dir, name)


# ------------------------------ prepare ------------------------------
def prepare(cfg: Config, samples: dict[str, list[dict]], agents: list[Agent], embed, nlp=None):
    ax = agent_features(agents, embed)
    graphs = {part: [build_graph(s, ax, embed, nlp) for s in tqdm(rows, desc=f"graphs[{part}]")]
              for part, rows in samples.items()}
    os.makedirs(cfg.cache_dir, exist_ok=True)
    torch.save(graphs, cfg.path("graphs.pt"))
    with open(cfg.path("samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)
    return graphs


# ------------------------------ collect ------------------------------
def collect(cfg: Config, backend: Backend, agents: list[Agent], samples: dict[str, list[dict]], dry_run=False) -> int:
    rows = [s for part in samples.values() for s in part]
    todo = backend.pending(agents, [s["question"] for s in rows])
    print(f"[collect] {len(rows)} questions x {len(agents)} agents = {len(rows) * len(agents)} calls; "
          f"{todo} not cached" + (" (dry run)" if dry_run else ""))
    if dry_run:
        return todo
    bar = tqdm(total=len(rows) * len(agents), desc="collect (agent calls)", unit="call")
    failed, t0 = 0, time.time()
    for n, s in enumerate(rows, 1):
        try:
            backend.answer_all(agents, s["question"], s["context"])
        except CallBudgetExceeded:
            raise
        except Exception as e:   # keep going: answers that succeeded are cached; rerun `collect` to fill the gaps
            failed += 1
            print(f"[collect] question failed ({type(e).__name__}: {str(e)[:120]}); continuing")
        bar.update(len(agents)); bar.set_postfix(new_api_calls=backend.calls, failed_questions=failed)
        # plain line per question: tqdm redraws are invisible in Kaggle's live log, printed lines are not
        el = time.time() - t0
        print(f"[collect] question {n}/{len(rows)} done | api calls so far {backend.calls} | failed {failed} | "
              f"{el / 60:.1f} min elapsed, ~{el / n * (len(rows) - n) / 60:.1f} min left", flush=True)
    bar.close()
    usage = getattr(backend, "usage", None)
    if usage and backend.calls:
        print(f"[collect] tokens: prompt={usage['prompt']} output={usage['output']} thoughts={usage['thoughts']} "
              f"(~{(usage['prompt'] + usage['output'] + usage['thoughts']) / backend.calls:.0f} per call)")
    st = getattr(backend, "stats", None)
    if st:
        print(f"[collect] HTTP requests: {st['requests']} total = {st['ok']} ok + {st['err_503']} x 503 + "
              f"{st['err_429']} x 429 + {st['err_other']} other errors; shared pauses: {st['pauses']}")
    if failed:
        print(f"[collect] {failed} question(s) incomplete: rerun collect to retry only the missing agent calls")
    return todo


def cached_answers(cache: AnswerCache, agents, question) -> dict[str, str]:
    out = {}
    for a in agents:
        v = cache.get(cache_key(a.model, a.role, question))
        if v is None:
            raise KeyError(f"no cached answer for {a.id} on {question[:50]!r}: run `collect` first")
        out[a.id] = clean_answer(v)   # old caches may hold raw JSON-wrapped replies
    return out


# ------------------------------ evaluation ------------------------------
@torch.no_grad()
def evaluate(model, graphs, answers, agents, k: int):
    """answers[i] = {agent_id: text}. Returns EM, F1 of the vote over the router's top-k agents."""
    model.eval()
    em = f1 = 0.0
    ids = [a.id for a in agents]
    for d, ans in zip(graphs, answers):
        p = torch.softmax(model(d)["logits"], -1)
        sel = [ids[i] for i in topk_indices(p.tolist(), k)]
        pred = aggregate_answers({a: ans[a] for a in sel}, {a: float(p[ids.index(a)]) for a in sel})
        em += exact_match(pred, d.answer_text); f1 += f1_score(pred, d.answer_text)
    n = max(len(graphs), 1)
    return em / n, f1 / n


def baselines(graphs, answers, agents) -> dict:
    ids = [a.id for a in agents]
    f1 = torch.tensor([[f1_score(ans[a], d.answer_text) for a in ids] for d, ans in zip(graphs, answers)])
    em = torch.tensor([[exact_match(ans[a], d.answer_text) for a in ids] for d, ans in zip(graphs, answers)], dtype=torch.float)
    vote = [aggregate_answers(ans, {a: 1.0 for a in ids}) for ans in answers]
    bb = {}
    for i, a in enumerate(agents):
        bb.setdefault(a.id.split("::")[0], []).append(i)
    return {"average agent": (float(em.mean()), float(f1.mean())),
            "majority vote (all agents)": (sum(exact_match(v, d.answer_text) for v, d in zip(vote, graphs)) / len(graphs),
                                            sum(f1_score(v, d.answer_text) for v, d in zip(vote, graphs)) / len(graphs)),
            "best agent": (float(em.mean(0).max()), float(f1.mean(0).max())),
            "best backbone (mean of its agents)": max((float(em[:, ix].mean()), float(f1[:, ix].mean())) for ix in bb.values()),
            "oracle (best agent per question)": (float(em.max(1).values.mean()), float(f1.max(1).values.mean())),
            "_per_agent": {a: (float(em[:, i].mean()), float(f1[:, i].mean())) for i, a in enumerate(ids)},
            "_f1": f1}


# ------------------------------ train ------------------------------
def train(cfg: Config, agents, graphs=None, log=print):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    graphs = graphs or torch.load(cfg.path("graphs.pt"), weights_only=False)
    retrofit_backbone_signal(graphs, agents)   # no-op for graphs built with the backbone signal
    cache = AnswerCache(cfg.path("answers.jsonl"))
    ans = {p: [cached_answers(cache, agents, d.question_text) for d in g] for p, g in graphs.items()}
    ids = [a.id for a in agents]
    f1 = torch.tensor([[f1_score(a[i], d.answer_text) for i in ids] for d, a in zip(graphs["train"], ans["train"])])
    types = json.load(open(cfg.types_path, encoding="utf-8")) if os.path.exists(cfg.types_path) else []
    tr = graphs["train"]
    model = RouterGNN(tr[0]["question"].x.size(-1), cfg.hid_dim, cfg.layers, tr[0].metadata(), type_vocab=types)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    base = baselines(graphs["val"], ans["val"], agents)
    log(f"[val baselines] best agent F1={base['best agent'][1]:.3f}  vote F1={base['majority vote (all agents)'][1]:.3f}  "
        f"oracle F1={base['oracle (best agent per question)'][1]:.3f}")
    os.makedirs(cfg.out_dir, exist_ok=True)
    best, ck, hist = -1.0, os.path.join(cfg.out_dir, "best.pt"), os.path.join(cfg.out_dir, "epochs.jsonl")
    open(hist, "w").close()
    for ep in range(1, cfg.epochs + 1):
        model.train(); tot = 0.0
        for i in random.sample(range(len(tr)), len(tr)):
            loss = routing_loss(model(tr[i]), soft_targets(f1[i], cfg.tau, cfg.eps), cfg.extra_kl)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
        vem, vf1 = evaluate(model, graphs["val"], ans["val"], agents, cfg.topk)
        saved = vf1 > best + 1e-12
        if saved:
            best = vf1; torch.save({"model": model.state_dict(), "metadata": tr[0].metadata(), "cfg": asdict(cfg), "epoch": ep}, ck)
        log(f"ep {ep:3d} | loss {tot / len(tr):.4f} | val EM {vem:.3f} F1@{cfg.topk} {vf1:.3f} | best agent {base['best agent'][1]:.3f}"
            + (" | saved" if saved else ""))
        with open(hist, "a") as f:
            f.write(json.dumps({"epoch": ep, "loss": tot / len(tr), "val_EM": vem, "val_F1": vf1}) + "\n")
    return ck


def report(cfg: Config, agents, graphs=None, ckpt=None) -> str:
    graphs = graphs or torch.load(cfg.path("graphs.pt"), weights_only=False)
    retrofit_backbone_signal(graphs, agents)   # no-op for graphs built with the backbone signal
    cache = AnswerCache(cfg.path("answers.jsonl"))
    ck = torch.load(ckpt or os.path.join(cfg.out_dir, "best.pt"), weights_only=False)
    types = json.load(open(cfg.types_path, encoding="utf-8")) if os.path.exists(cfg.types_path) else []
    te = graphs["test"]; ans = [cached_answers(cache, agents, d.question_text) for d in te]
    model = RouterGNN(te[0]["question"].x.size(-1), cfg.hid_dim, cfg.layers, ck["metadata"], type_vocab=types)
    model.load_state_dict(ck["model"])
    b = baselines(te, ans, agents)
    rows = [f"| {n} | {em * 100:.1f} | {f1 * 100:.1f} |" for n, (em, f1) in ((n, v) for n, v in b.items() if not n.startswith("_"))]
    A = len(agents)
    for k in sorted({1, 3, 5, 10, A}):
        if k <= A:
            em, f1 = evaluate(model, te, ans, agents, k)
            rows.append(f"| **router top-{k}** | {em * 100:.1f} | {f1 * 100:.1f} |")
    pa = [f"| {a} | {em * 100:.1f} | {f1 * 100:.1f} |" for a, (em, f1) in b["_per_agent"].items()]
    md = (f"# Test report ({len(te)} questions, {A} agents, best epoch {ck['epoch']})\n\n| method | EM | F1 |\n|---|---|---|\n"
          + "\n".join(rows) + "\n\n## Per agent\n\n| agent | EM | F1 |\n|---|---|---|\n" + "\n".join(pa) + "\n")
    with open(os.path.join(cfg.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md
