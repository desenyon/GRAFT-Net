"""Topology edge scoring: pairwise dot-product / MLP scoring."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MLPEdgeScorer(nn.Module):
    """Pairwise MLP edge scorer producing soft adjacency logits."""

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, N, D)
        Returns:
            scores: (B, N, N) unnormalised edge logits
        """
        return self.score(*self.project(x))

    def project(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # W[x_i, x_j] = W_i x_i + W_j x_j. Preserve the old checkpoint layout.
        first = self.net[0]
        assert isinstance(first, nn.Linear)
        left, right = first.weight.chunk(2, dim=1)
        return F.linear(x, left, first.bias), F.linear(x, right)

    def score(self, receivers: Tensor, senders: Tensor) -> Tensor:
        pair = receivers.unsqueeze(2) + senders.unsqueeze(1)
        return self.net[2](self.net[1](pair)).squeeze(-1)


class BilinearEdgeScorer(nn.Module):
    """Directed low-rank scores without a (batch, tokens, tokens, width) activation."""

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.receiver = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.sender = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.scale = hidden_dim**-0.5

    def forward(self, x: Tensor) -> Tensor:
        return self.score(*self.project(x))

    def project(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.receiver(x), self.sender(x)

    def score(self, receivers: Tensor, senders: Tensor) -> Tensor:
        return (receivers @ senders.transpose(-1, -2)) * self.scale
