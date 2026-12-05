import torch
from agentrouter import soft_targets, routing_loss, f1_score, exact_match, aggregate_answers, topk_indices


def test_soft_targets():
    p = soft_targets(torch.tensor([0.9, 0.1, 0.0]))
    assert abs(float(p.sum()) - 1) < 1e-6 and p.argmax() == 0
    u = soft_targets(torch.zeros(4))
    assert torch.allclose(u, torch.full((4,), 0.25))


def test_loss_zero_at_target():
    t = torch.tensor([0.7, 0.2, 0.1])
    out = {"logits": t.log(), "p_task": t}
    assert float(routing_loss(out, t)) < 1e-5
    out["logits"] = torch.zeros(3)
    assert float(routing_loss(out, t, extra_kl=False)) > 0.05


def test_em_f1():
    assert exact_match("The Eiffel Tower!", "the eiffel tower") == 1
    assert f1_score("eiffel tower", "the eiffel tower") > 0.79
    assert f1_score("", "x") == 0.0 and f1_score("", "") == 1.0


def test_vote_and_topk():
    ans = {"a": "Paris", "b": "paris", "c": "Rome"}
    assert aggregate_answers(ans, {"a": .3, "b": .3, "c": .5}).lower() == "paris"
    assert aggregate_answers(ans, {"a": .1, "b": .1, "c": .5}) == "Rome"
    assert aggregate_answers({"a": " "}, {"a": 1}) == ""
    assert topk_indices([.3, .3, .4], 2) == [2, 0]      # tie -> lower index
    assert topk_indices([.3, .3, .4], 0) == [2, 0, 1]
