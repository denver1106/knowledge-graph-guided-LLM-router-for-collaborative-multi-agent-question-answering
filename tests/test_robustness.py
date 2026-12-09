import os
from agentrouter import pipeline as P
from agentrouter.backends import AnswerCache, Backend, build_agents
from agentrouter.metrics import clean_answer
from conftest import ROOT

FENCED = '```json\n{"answer": "Arthur\'s Magazine"}\n```'


def test_clean_answer():
    assert clean_answer(FENCED) == "Arthur's Magazine"
    assert clean_answer('{"answer": "Paris", "reasoning": "x"}') == "Paris"
    assert clean_answer('{"answer": 1998}') == "1998"
    assert clean_answer("  Paris ") == "Paris"
    assert clean_answer("```\nParis\n```") == "Paris"
    assert clean_answer("") == "" and clean_answer(None) == ""
    assert clean_answer(clean_answer(FENCED)) == "Arthur's Magazine"        # idempotent


class Flaky(Backend):
    """Every call for question 'bad' raises (like a persistent 503); others return a fenced JSON reply."""
    def _call(self, agent, question, context):
        if question == "bad":
            raise RuntimeError("503 UNAVAILABLE")
        return FENCED


def test_collect_survives_failures_and_stores_clean_answers(tmp_path, capsys):
    cfg = P.Config(cache_dir=str(tmp_path), roles_path=os.path.join(ROOT, "prompts", "roles.json"))
    agents = build_agents(cfg.roles_path, cfg.backbones, cfg.roles)
    rows = [{"question": q, "context": "c", "answer": "a"} for q in ("q1", "bad", "q2")]
    be = Flaky(cache=AnswerCache(cfg.path("a.jsonl")))
    P.collect(cfg, be, agents, {"train": rows})
    out = capsys.readouterr().out
    assert "1 question(s) incomplete" in out
    assert be.pending(agents, ["q1", "q2"]) == 0 and be.pending(agents, ["bad"]) == 12   # only the gap remains
    assert be.cache.get(next(iter(be.cache._d))) == "Arthur's Magazine"                  # cache holds the clean answer
