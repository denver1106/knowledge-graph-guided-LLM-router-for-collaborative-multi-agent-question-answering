import os, pytest
from agentrouter.backends import (Agent, AnswerCache, RateLimiter, SyntheticBackend, CallBudgetExceeded,
                                  build_agents)
from conftest import ROOT

AGENTS = build_agents(os.path.join(ROOT, "prompts", "roles.json"),
                      {"g31": "gemma-4-31b-it", "g26": "gemma-4-26b-a4b-it"},
                      ["raw", "cot", "sc", "mad", "react_reflect", "summary"])


def test_grid_is_12_agents():
    assert len(AGENTS) == 12 and len({a.id for a in AGENTS}) == 12 and all(a.prompt for a in AGENTS)


def test_cache_and_budget(tmp_path):
    b = SyntheticBackend({"q": "x"}, {}, cache=AnswerCache(str(tmp_path / "a.jsonl")), max_calls=12)
    assert b.pending(AGENTS, ["q"]) == 12
    first = b.answer_all(AGENTS, "q")
    assert b.calls == 12 and b.pending(AGENTS, ["q"]) == 0
    assert b.answer_all(AGENTS, "q") == first and b.calls == 12          # cache hit, no new calls
    b2 = SyntheticBackend({"q": "x"}, {}, cache=AnswerCache(str(tmp_path / "a.jsonl")))
    assert b2.answer_all(AGENTS, "q") == first and b2.calls == 0          # survives restart
    b3 = SyntheticBackend({"q2": "x"}, {}, max_calls=3)
    with pytest.raises(CallBudgetExceeded):
        b3.answer_all(AGENTS, "q2")


def test_rate_limiter_windows():
    t = [0.0]
    rl = RateLimiter(rpm=2, tpm=1000, rpd=5, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    rl.acquire(100); rl.acquire(100)
    start = t[0]; rl.acquire(100)                    # third request must wait for the 60 s window
    assert t[0] - start >= 59
    rl2 = RateLimiter(rpm=100, tpm=1000, rpd=100, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    rl2.acquire(600); s = t[0]; rl2.acquire(600)     # token window forces a wait too
    assert t[0] - s >= 59


def test_daily_cap():
    rl = RateLimiter(rpm=100, tpm=10**6, rpd=2, clock=lambda: 0.0, sleep=lambda s: None)
    rl.acquire(1); rl.acquire(1)
    with pytest.raises(RuntimeError):
        rl.acquire(1)
