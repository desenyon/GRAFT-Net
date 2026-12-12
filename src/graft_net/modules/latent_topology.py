"""Latent Topology Learning module.

Learns a sparse directed graph over tokens and performs message passing.
Graph contribution is fused with attention output via a gated residual.
Ablation path (use_latent_topology=False): graph_state=zeros, adjacency=identity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from graft_net.models.config import GraftNetConfig
from graft_net.topology.edge_scorer import BilinearEdgeScorer, MLPEdgeScorer
from graft_net.topology.message_passing import GraphMessagePassing
from graft_net.topology.sparsify import topk_adjacency
from graft_net.utils.tensor import masked_softmax


@dataclass
class TopologyOutput:
    """Chunked inference returns empty adjacency tensors and retains scalar diagnostics."""

    graph_state: Tensor  # (B, N, D) post-aggregation node representations
    soft_adjacency: Tensor  # (B, N, N) softmax-normalised edge weights
    hard_adjacency: Tensor  # (B, N, N) bool top-k adjacency
    graph_entropy: Tensor  # () scalar, mean per-node edge distribution entropy
    mean_degree: Tensor  # () scalar, mean out-degree


class LatentTopologyModule(nn.Module):
    """Latent topology learning: edge scoring → sparsification → message passing."""

    def __init__(self, cfg: GraftNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.embed_dim

        scorer = BilinearEdgeScorer if cfg.topology_scorer == "bilinear" else MLPEdgeScorer
        self.edge_scorer = scorer(d, cfg.topology_edge_hidden)
        self.message_passing = GraphMessagePassing(d)
        # Gating: learned scalar gate per token
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())

    def forward(
        self, x: Tensor, attention_mask: Tensor | None = None, observed: Tensor | None = None
    ) -> TopologyOutput:
        b, n, _d = x.shape

        chunk = self.cfg.inference_chunk_size
        if chunk and n > chunk and not self.training and not torch.is_grad_enabled():
            return self._chunked(x, attention_mask, observed, chunk)

        if not self.cfg.use_latent_topology:
            zeros = torch.zeros_like(x)
            identity = (
                torch.eye(n, device=x.device, dtype=torch.bool).unsqueeze(0).expand(b, -1, -1)
            )
            identity_float = identity.float()
            return TopologyOutput(
                graph_state=zeros,
                soft_adjacency=identity_float,
                hard_adjacency=identity,
                graph_entropy=torch.tensor(0.0, device=x.device),
                mean_degree=torch.tensor(1.0, device=x.device),
            )

        # Score edges
        edge_logits = self.edge_scorer(x)  # (B, N, N)
        valid = torch.ones_like(edge_logits, dtype=torch.bool)
        if attention_mask is not None:
            valid = attention_mask[:, :, None] & attention_mask[:, None, :]
        if observed is not None:
            # All observed neighbors and self are candidates. Soft weights avoid
            # order-dependent tie breaking on indistinguishable graph nodes.
            valid = valid & ((observed > 0) | torch.eye(n, dtype=torch.bool, device=x.device))
        soft_adj = masked_softmax(edge_logits, valid)
        if observed is not None:
            hard_adj = valid
            adjacency = soft_adj
        else:
            masked_logits = edge_logits.masked_fill(~valid, float("-inf"))
            hard_adj = topk_adjacency(masked_logits, k=self.cfg.topology_topk) & valid
            # Hard uniform top-k forward, biased soft surrogate backward even at k=1.
            hard_weights = hard_adj.to(x.dtype)
            hard_weights = hard_weights / hard_weights.sum(-1, keepdim=True).clamp(min=1)
            adjacency = hard_weights + (soft_adj - soft_adj.detach())

        # Diagnostics
        entropy = self._entropy(soft_adj)
        degree = hard_adj.float().sum(-1)
        if attention_mask is not None:
            entropy, degree = entropy[attention_mask], degree[attention_mask]

        graph_state = self.message_passing(x, adjacency)

        # Gated fusion: model decides how much topology dominates
        gate_input = torch.cat([x, graph_state], dim=-1)
        gate = self.gate(gate_input)  # (B, N, D)
        graph_state = gate * graph_state
        if attention_mask is not None:
            graph_state = graph_state * attention_mask.unsqueeze(-1)

        return TopologyOutput(
            graph_state=graph_state,
            soft_adjacency=soft_adj,
            hard_adjacency=hard_adj,
            graph_entropy=entropy.mean(),
            mean_degree=degree.mean(),
        )

    @staticmethod
    def _entropy(probabilities: Tensor) -> Tensor:
        p = probabilities.float()
        return -(p * p.clamp(min=1e-8).log()).sum(-1)

    def _chunked(
        self, x: Tensor, mask: Tensor | None, observed: Tensor | None, chunk: int
    ) -> TopologyOutput:
        """Restrict intermediate edge storage to one tile of receiver rows."""
        b, n, _ = x.shape
        empty = x.new_empty((b, 0, n))
        if not self.cfg.use_latent_topology:
            return TopologyOutput(
                torch.zeros_like(x), empty, empty.bool(), x.new_zeros(()), x.new_ones(())
            )
        receivers, senders = self.edge_scorer.project(x)
        messages = self.message_passing.msg_proj(x)
        nodes = torch.arange(n, device=x.device)
        batches = torch.arange(b, device=x.device)[:, None, None]
        parts, entropies, degrees = [], [], []
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            scores = self.edge_scorer.score(receivers[:, rows], senders)
            valid = torch.ones_like(scores, dtype=torch.bool)
            if mask is not None:
                valid = mask[:, rows, None] & mask[:, None, :]
            if observed is not None:
                valid = valid & ((observed[:, rows] > 0) | (nodes[rows, None] == nodes[None, :]))
            probs = masked_softmax(scores, valid)
            entropies.append(self._entropy(probs))
            if observed is None:
                indices = (
                    scores.masked_fill(~valid, -torch.inf)
                    .topk(min(self.cfg.topology_topk, n), dim=-1)
                    .indices
                )
                keep = valid.gather(-1, indices)
                degrees.append(keep.float().sum(-1))
                selected = messages[batches, indices]
                parts.append(
                    (selected * keep.unsqueeze(-1)).sum(-2)
                    / keep.sum(-1, keepdim=True).clamp(min=1)
                )
            else:
                degrees.append(valid.float().sum(-1))
                weights = probs.to(messages.dtype)
                parts.append(
                    torch.bmm(weights, messages) / weights.sum(-1, keepdim=True).clamp(min=1)
                )
        graph = self.message_passing.out_proj(torch.cat(parts, dim=1))
        graph = self.gate(torch.cat([x, graph], dim=-1)) * graph
        entropy, degree = torch.cat(entropies, dim=1), torch.cat(degrees, dim=1)
        if mask is not None:
            graph = graph * mask.unsqueeze(-1)
            entropy, degree = entropy[mask], degree[mask]
        return TopologyOutput(graph, empty, empty.bool(), entropy.mean(), degree.mean())
