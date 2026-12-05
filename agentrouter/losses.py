import torch
import torch.nn.functional as F


def soft_targets(f1: torch.Tensor, tau: float = 0.25, eps: float = 1e-3) -> torch.Tensor:
    """Per-agent F1 [A] -> target distribution [A]: softmax(F1/tau) smoothed with eps (uniform if all F1 <= 0)."""
    p = torch.full_like(f1, 1.0 / f1.numel()) if bool((f1 <= 0).all()) else torch.softmax(f1 / max(tau, 1e-6), 0)
    return (1 - eps) * p + eps / f1.numel()


def routing_loss(out: dict, target: torch.Tensor, extra_kl: bool = True) -> torch.Tensor:
    """KL(target || softmax(logits)) [+ KL(target || p_task)].

    Uses the true KL (sum over agents). The original used reduction="batchmean" on a 1-D
    tensor, i.e. the same value divided by the number of agents.
    """
    target = target / (target.sum() + 1e-9)
    loss = F.kl_div(F.log_softmax(out["logits"], -1), target, reduction="sum")
    if extra_kl:
        loss = loss + F.kl_div(torch.log(out["p_task"] + 1e-9), target, reduction="sum")
    return loss
