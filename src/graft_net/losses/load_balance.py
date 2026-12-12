"""Load-balance loss: prevent expert collapse in MoE routing."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def load_balance_loss(routing_scores: Tensor, expert_load: Tensor | None = None) -> Tensor:
    """Encourage uniform expert utilisation.

    Uses the auxiliary loss from Switch Transformer:
    L_balance = num_experts * sum_i(f_i * P_i)
    where f_i = fraction of tokens routed to expert i,
          P_i = mean routing probability for expert i.

    Args:
        expert_load: Measured top-k assignment fractions. Defaults to top-1.
        routing_scores: (B, N, E) unnormalised logits.

    Returns:
        Scalar load-balance penalty.
    """
    probs = F.softmax(routing_scores.float(), dim=-1)  # (B, N, E)
    _b, _n, e = probs.shape
    if expert_load is None:
        expert_load = F.one_hot(probs.argmax(-1), num_classes=e).float().mean(dim=(0, 1))
    return e * (expert_load.detach() * probs.mean(dim=(0, 1))).sum()
