"""Smoke test for RouterGNN on synthetic hetero graphs (no LLM, no dataset, no network).

Checks: forward shapes, finite loss / gradients, learning (loss drop, top-1 hit vs chance),
checkpoint round trip, instance-norm path and unknown-type fallback.
"""
import argparse
import importlib.util
import os
import sys

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_router_cls():
    # Import model.py directly: the package __init__ pulls in LLM deps (openai, together).
    spec = importlib.util.spec_from_file_location("router_model", os.path.join(ROOT, "agentrouter_train", "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RouterGNN


# ------------------------- synthetic data -------------------------
BB = ["gpt_oss_20b", "llama3_8b_lite", "mixtral_8x7b", "qwen2p5_7b_turbo"]
ROLES = ["cot", "mad", "raw", "react_reflect", "sc", "summary"]
TYPES = ["comparison::location", "inference::time", "compositional::person",
         "bridge_comparison::boolean", "comparison::relation"]
NA = 24


def make_world(dim, seed):
    g = torch.Generator().manual_seed(seed)
    agent_x = torch.randn(NA, dim, generator=g)
    type_proto = torch.randn(len(TYPES), dim, generator=g) * 2.0
    # per-type skill profile: low baseline, a few strong agents
    skill = 0.1 + 0.15 * torch.rand(len(TYPES), NA, generator=g)
    for t in range(len(TYPES)):
        best = torch.randperm(NA, generator=g)[:3]
        skill[t, best] = 0.75 + 0.2 * torch.rand(3, generator=g)
    return agent_x, type_proto, skill


def make_graph(world, dim, rng, give_type=True):
    agent_x, type_proto, skill = world
    t = int(torch.randint(len(TYPES), (1,), generator=rng))
    q = type_proto[t] + 0.5 * torch.randn(dim, generator=rng)
    E = int(torch.randint(3, 9, (1,), generator=rng))
    d = HeteroData()
    d["question"].x = q.unsqueeze(0)
    d["entity"].x = torch.randn(E, dim, generator=rng)
    d["agent"].x = agent_x.clone()
    ee = torch.combinations(torch.arange(E), 2).t()
    d["entity", "co_occur", "entity"].edge_index = torch.cat([ee, ee.flip(0)], 1)
    ei = torch.arange(E)
    d["question", "q_ref", "entity"].edge_index = torch.stack([torch.zeros(E, dtype=torch.long), ei])
    d["entity", "q_ref_rev", "question"].edge_index = torch.stack([ei, torch.zeros(E, dtype=torch.long)])
    ag = torch.arange(NA).repeat_interleave(E)
    en = torch.arange(E).repeat(NA)
    d["agent", "manages", "entity"].edge_index = torch.stack([ag, en])
    d["entity", "managed_by", "agent"].edge_index = torch.stack([en, ag])
    aa = torch.arange(NA)
    d["question", "q2agent", "agent"].edge_index = torch.stack([torch.zeros(NA, dtype=torch.long), aa])
    d["agent", "q2agent_rev", "question"].edge_index = torch.stack([aa, torch.zeros(NA, dtype=torch.long)])
    f1 = (skill[t] + 0.08 * torch.randn(NA, generator=rng)).clamp(0, 1)
    d.f1 = f1
    d.type_idx = t
    if give_type:
        d.question_type = TYPES[t]
    return d


def soft_target(f1, tau=0.25, eps=1e-3):
    p = torch.softmax(f1 / tau, 0)
    return (1 - eps) * p + eps / len(f1)


def loss_fn(out, f1):
    tgt = soft_target(f1)
    l_main = F.kl_div(F.log_softmax(out["logits"], -1), tgt, reduction="sum")
    l_type = F.kl_div(torch.log(out["p_task"] + 1e-9), tgt, reduction="sum")
    return l_main + l_type, l_main, l_type


@torch.no_grad()
def evaluate(model, graphs, k=3):
    model.eval()
    hit1 = f1_top1 = f1_topk = f1_rand = f1_orc = 0.0
    for d in graphs:
        out = model(d)
        f1 = d.f1
        order = out["logits"].argsort(descending=True)
        hit1 += float(f1[order[0]] >= f1.max() - 0.1)  # top-1 is (near-)optimal
        f1_top1 += float(f1[order[0]])
        f1_topk += float(f1[order[:k]].mean())
        f1_rand += float(f1.mean())
        f1_orc += float(f1.max())
    n = len(graphs)
    return dict(hit1=hit1 / n, f1_top1=f1_top1 / n, f1_topk=f1_topk / n, f1_rand=f1_rand / n, f1_oracle=f1_orc / n)


@torch.no_grad()
def mean_loss(model, graphs):
    model.eval()
    return sum(float(loss_fn(model(d), d.f1)[0]) for d in graphs) / len(graphs)


def train(model, tr, va, epochs, lr, log=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = mean_loss(model, tr)
    last = first
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for i in torch.randperm(len(tr)).tolist():
            d = tr[i]
            out = model(d)
            loss, _, _ = loss_fn(out, d.f1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        tot /= len(tr)
        last = tot
        if log and (ep == 1 or ep % 3 == 0 or ep == epochs):
            m = evaluate(model, va)
            print(f"ep {ep:2d} loss={tot:.4f} val hit1={m['hit1']:.3f} F1@1={m['f1_top1']:.3f} F1@3={m['f1_topk']:.3f}")
    return first, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    RouterGNN = load_router_cls()
    world = make_world(args.dim, args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    tr = [make_graph(world, args.dim, rng) for _ in range(args.n_train)]
    va = [make_graph(world, args.dim, rng) for _ in range(50)]
    te = [make_graph(world, args.dim, rng) for _ in range(50)]
    metadata = tr[0].metadata()
    checks = {}

    def build(**kw):
        return RouterGNN(in_dim=args.dim, hid_dim=args.hid, num_layers=2, metadata=metadata,
                         bb_vocab=BB, role_vocab=ROLES, type_vocab=TYPES, **kw)

    # 1. shapes
    model = build()
    out = model(tr[0])
    checks["shapes"] = (out["logits"].shape == (NA,) and out["task_logits"].shape == (NA,)
                        and abs(float(out["p_task"].sum()) - 1) < 1e-5 and out["type_id"] == tr[0].type_idx)

    # 2. finite loss + gradients
    loss, _, _ = loss_fn(out, tr[0].f1)
    loss.backward()
    live = ["lin_q", "lin_e", "lin_a", "convs", "head_q", "head_a", "scorer", "type_emb", "head_t", "scorer_t"]
    zero = [p for p in live if not any(
        (n.startswith(p) and q.grad is not None and q.grad.abs().sum() > 0) for n, q in model.named_parameters())]
    checks["finite_loss"] = bool(torch.isfinite(loss))
    checks["grads_nonzero"] = not zero
    if zero:
        print("no gradient on:", zero)

    # 3. learning
    model = build()
    base = evaluate(model, te)
    print(f"untrained test: hit1={base['hit1']:.3f}  F1@1={base['f1_top1']:.3f}  "
          f"(random F1={base['f1_rand']:.3f}, oracle={base['f1_oracle']:.3f})")
    first, last = train(model, tr, va, args.epochs, args.lr)
    print(f"train loss {first:.3f} -> {last:.3f}")
    res = evaluate(model, te)
    print(f"trained  test: hit1={res['hit1']:.3f}  F1@1={res['f1_top1']:.3f}  F1@3={res['f1_topk']:.3f}")
    checks["loss_drop>50%"] = last < 0.5 * first
    checks["hit1>>chance"] = res["hit1"] > 0.5  # chance with ~3 near-best of 24 is ~0.15
    checks["beats_random_F1"] = res["f1_top1"] > res["f1_rand"] + 0.2

    # 4. checkpoint round trip
    path = os.path.join(ROOT, "runs", "smoke", "router.ckpt.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "metadata": metadata}, path)
    m2 = build()
    m2.load_state_dict(torch.load(path, map_location="cpu")["model"], strict=False)
    model.eval(); m2.eval()
    with torch.no_grad():
        checks["ckpt_roundtrip"] = torch.allclose(model(te[0])["logits"], m2(te[0])["logits"], atol=1e-6)

    # 5. unknown / missing type fallback
    d = make_graph(world, args.dim, rng, give_type=False)
    with torch.no_grad():
        o = model(d)
        d.question_type = "never::seen"
        o2 = model(d)
    checks["type_fallback"] = o["type_id"] is None and o2["type_id"] is None and torch.isfinite(o["task_logits"]).all()

    # 6. instance norm path
    mi = build(use_instance_norm=True)
    fi, la = train(mi, tr, va, 6, args.lr, log=False)
    checks["instance_norm_trains"] = la < fi

    print("\nChecks:")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
