"""The slim model must reproduce the original RouterGNN exactly when given its weights."""
import pytest, torch
import smoke_router as S
from agentrouter import RouterGNN


@pytest.mark.parametrize("inorm", [False, True])
def test_matches_original(inorm):
    Orig = S.load_router_cls()
    torch.manual_seed(0)
    world = S.make_world(16, 0)
    rng = torch.Generator().manual_seed(1)
    graphs = [S.make_graph(world, 16, rng, give_type=(i % 2 == 0)) for i in range(6)]
    md = graphs[0].metadata()
    old = Orig(in_dim=16, hid_dim=32, num_layers=2, metadata=md, bb_vocab=S.BB, role_vocab=S.ROLES,
               type_vocab=S.TYPES, use_instance_norm=inorm)
    new = RouterGNN(16, 32, 2, md, type_vocab=S.TYPES, use_instance_norm=inorm)
    res = new.load_state_dict(old.state_dict(), strict=False)
    assert not res.missing_keys, res.missing_keys          # every new parameter exists in the original
    assert all(k.split(".")[0] not in dict(new.named_children()) for k in res.unexpected_keys)  # only dead layers dropped
    old.eval(); new.eval()
    with torch.no_grad():
        for d in graphs:
            a, b = old(d), new(d)
            for key in ("logits", "task_logits", "p_task"):
                assert torch.allclose(a[key], b[key], atol=1e-6), key
            assert a["type_id"] == b["type_id"]


def test_any_agent_count():
    world = S.make_world(8, 0)
    rng = torch.Generator().manual_seed(1)
    d = S.make_graph(world, 8, rng)
    m = RouterGNN(8, 16, 1, d.metadata(), type_vocab=S.TYPES).eval()
    assert m(d)["logits"].shape == (24,)
