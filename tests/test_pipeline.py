"""End to end on synthetic questions: prepare -> collect -> train -> report, offline."""
import os, random, torch
from agentrouter import pipeline as P
from agentrouter.backends import AnswerCache, SyntheticBackend, build_agents
from agentrouter.data import HashEmbedder, build_graph, extract_entities
from conftest import ROOT


def fake(n, tag):
    names = ["Alder", "Briar", "Cedar", "Dunmore", "Elmsworth", "Fairhaven", "Gresham", "Holloway"]
    out = []
    for i in range(n):
        a, b = random.Random(i + hash(tag) % 97).sample(names, 2)
        out.append({"id": f"{tag}{i}", "question": f"Which town is older, {a} {tag}{i} or {b}?",
                    "context": f"Title: {a}\n{a} {tag}{i} was founded in 18{i % 90:02d}.\n\nTitle: {b}\n{b} was founded in 17{i % 90:02d}.",
                    "answer": b if i % 2 else a, "type": "comparison" if i % 2 else "bridge"})
    return out


def test_entities_and_graph():
    assert "Dunmore" in extract_entities("The town of Dunmore was founded by John Smith in 1850.")
    s = fake(1, "x")[0]
    e = HashEmbedder(16)
    d = build_graph(s, e(["a"] * 12), e)
    assert d["agent"].x.shape == (12, 16) and d["entity"].x.size(0) >= 1
    assert d["agent", "manages", "entity"].edge_index.size(1) == 12 * d["entity"].x.size(0)


def test_end_to_end(tmp_path):
    cfg = P.Config(cache_dir=str(tmp_path / "c"), out_dir=str(tmp_path / "o"), epochs=8, hid_dim=32, lr=1e-3,
                   roles_path=os.path.join(ROOT, "prompts", "roles.json"), types_path=os.path.join(ROOT, "prompts", "hotpotqa.json"))
    agents = build_agents(cfg.roles_path, cfg.backbones, cfg.roles)
    samples = {"train": fake(40, "t"), "val": fake(10, "v"), "test": fake(16, "e")}
    P.prepare(cfg, samples, agents, HashEmbedder(64))
    rng = random.Random(0)
    skill = {a.id: (0.9 if a.id == agents[3].id else 0.2) for a in agents}   # one clearly best agent
    gold = {s["question"]: s["answer"] for r in samples.values() for s in r}
    be = SyntheticBackend(gold, skill, cache=AnswerCache(cfg.path("answers.jsonl")))
    assert P.collect(cfg, be, agents, samples, dry_run=True) == 66 * 12 and be.calls == 0
    P.collect(cfg, be, agents, samples)
    assert P.collect(cfg, be, agents, samples, dry_run=True) == 0
    P.train(cfg, agents, log=lambda *_: None)
    md = P.report(cfg, agents)
    assert "router top-1" in md and "oracle" in md and os.path.exists(os.path.join(cfg.out_dir, "report.md"))
    g = torch.load(cfg.path("graphs.pt"), weights_only=False)["test"]
    ans = [P.cached_answers(AnswerCache(cfg.path("answers.jsonl")), agents, d.question_text) for d in g]
    b = P.baselines(g, ans, agents)
    ck = torch.load(os.path.join(cfg.out_dir, "best.pt"), weights_only=False)
    from agentrouter import RouterGNN
    m = RouterGNN(64, 32, 2, ck["metadata"], type_vocab=["comparison", "bridge"]); m.load_state_dict(ck["model"])
    _, f1_top1 = P.evaluate(m, g, ans, agents, 1)
    assert f1_top1 > b["average agent"][1] + 0.1       # router beats picking an agent at random


def test_backbones_are_distinguishable():
    import torch
    from agentrouter.data import HashEmbedder, agent_features, build_graph, retrofit_backbone_signal
    agents = build_agents(os.path.join(ROOT, "prompts", "roles.json"),
                          {"g31": "gemma-4-31b-it", "g26": "gemma-4-26b-a4b-it"},
                          ["raw", "cot", "sc", "mad", "react_reflect", "summary"])
    x = torch.nn.functional.normalize(agent_features(agents, HashEmbedder(128)), dim=-1)
    same_role = [float(x[i] @ x[i + 6]) for i in range(6)]
    assert max(same_role) < 0.8, same_role               # was 0.99+ before the backbone signal
    # retrofit adds the signal once to old graphs and is idempotent
    d = build_graph(fake(1, "z")[0], torch.nn.functional.normalize(HashEmbedder(128)([a.prompt for a in agents]), dim=-1), HashEmbedder(128))
    d.bb_signal = False
    g = {"train": [d]}
    retrofit_backbone_signal(g, agents); once = d["agent"].x.clone(); retrofit_backbone_signal(g, agents)
    assert torch.equal(once, d["agent"].x)
