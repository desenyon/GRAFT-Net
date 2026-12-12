"""Token dispatch shared by the GRAFT and conventional MoE backbones."""

import torch
from torch import Tensor, nn


def dispatch(
    x: Tensor, indices: Tensor, experts: nn.ModuleList, mask: Tensor | None = None
) -> Tensor:
    """Evaluate one FFN per requested (valid token, expert) pair, in slot order."""
    tokens = x.flatten(0, 1)
    slots = indices.flatten(0, 1)
    if mask is not None:
        slots = slots.masked_fill(~mask.reshape(-1, 1), -1)
    # Slots are unique, so no atomic reduction or capacity-based token dropping.
    values = x.new_zeros((*slots.shape, x.size(-1)))
    for i, expert in enumerate(experts):
        rows, cols = torch.where(slots == i)
        if rows.numel():
            values[rows, cols] = expert(tokens.index_select(0, rows)).to(x.dtype)
    return values.view(*indices.shape, x.size(-1))


def add_probes(indices: Tensor, num_experts: int, count: int) -> Tensor:
    """Uniform sample without replacement from the unselected experts."""
    noise = torch.rand(*indices.shape[:-1], num_experts, device=indices.device)
    noise.scatter_(-1, indices, -1)
    return torch.cat((indices, noise.topk(count).indices), dim=-1)
