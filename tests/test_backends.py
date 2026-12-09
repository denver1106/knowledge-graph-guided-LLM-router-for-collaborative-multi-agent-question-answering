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


# ---- GeminiBackend with a fake client (no network, no google libs) ----
class _Resp:
    text = '```json\n{"answer": "Paris"}\n```'
    usage_metadata = type("U", (), {"prompt_token_count": 100, "candidates_token_count": 5, "thoughts_token_count": 0})()


class _FakeTypes:
    class GenerateContentConfig:
        def __init__(self, **kw): self.kw = kw
    class ThinkingConfig:
        def __init__(self, **kw): self.kw = kw


class _FakeClient:
    def __init__(self, fail_first=0, msg="503 UNAVAILABLE. high demand"):
        self.n, self.fail_first, self.msg = 0, fail_first, msg
        self.models = self

    def generate_content(self, **kw):
        self.n += 1
        if self.n <= self.fail_first:
            raise RuntimeError(self.msg)
        return _Resp()


def _gb(client, **kw):
    from agentrouter.backends import GeminiBackend
    now = [0.0]
    adv = lambda s: now.__setitem__(0, now[0] + s)          # fake clock: sleeping advances time instantly
    return GeminiBackend(RateLimiter(rpm=10**6, tpm=10**9, rpd=10**9, clock=lambda: now[0], sleep=adv),
                         client=client, types=_FakeTypes, sleep=adv, clock=lambda: now[0], **kw)


def test_gemini_counts_every_request_and_parses():
    c = _FakeClient(fail_first=5)
    b = _gb(c, streak_pause_after=3)
    out = b.answer(AGENTS[0], "q", "ctx")
    assert out == "Paris"                                           # fenced JSON cleaned
    assert b.stats["requests"] == c.n == 6 and b.stats["ok"] == 1 and b.stats["err_503"] == 5
    assert b.stats["pauses"] == 1                                   # 3 consecutive failures -> one shared pause
    assert b.usage["prompt"] == 100


def test_gemini_max_calls_caps_requests_not_calls():
    from agentrouter.backends import CallBudgetExceeded
    b = _gb(_FakeClient(fail_first=100), max_calls=4, retries=8)
    with pytest.raises(CallBudgetExceeded):
        b.answer(AGENTS[0], "q", "")
    assert b.stats["requests"] == 4                                  # retries count toward the cap


def test_gemini_429_classified():
    b = _gb(_FakeClient(fail_first=1, msg="429 RESOURCE_EXHAUSTED"))
    b.answer(AGENTS[0], "q", "")
    assert b.stats["err_429"] == 1 and b.stats["err_503"] == 0
