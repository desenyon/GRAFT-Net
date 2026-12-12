"""Controlled tasks where feature frequencies alone do not identify the answer."""

import torch
from torch import Tensor
from torch.utils.data import Dataset


class AssociativeRecall(Dataset[dict[str, Tensor]]):
    """Each token binds a key to a value. The last token contains only a query key."""

    def __init__(self, num_samples: int, seq_len: int, embed_dim: int, num_classes: int, seed: int):
        keys = seq_len - 1
        if num_classes < 2 or keys < 2 or keys % num_classes or embed_dim < keys + num_classes:
            raise ValueError(
                "Recall needs equal copies of each class and room for one-hot keys and values"
            )
        rng = torch.Generator().manual_seed(seed)
        self.inputs = torch.zeros(num_samples, seq_len, embed_dim)
        order = torch.rand(num_samples, keys, generator=rng).argsort(dim=1)
        values = torch.rand(num_samples, keys, generator=rng).argsort(dim=1) % num_classes
        index = torch.arange(num_samples)
        query = torch.randint(keys, (num_samples,), generator=rng)
        self.labels = values[index, query]
        # A separate random order makes absolute position uninformative.
        self.inputs[:, :keys, :keys] = torch.eye(keys)[order]
        self.inputs[:, :keys, keys : keys + num_classes] = torch.eye(num_classes)[values]
        self.inputs[index, -1, order[index, query]] = 1

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return {"inputs": self.inputs[idx], "labels": self.labels[idx]}

    def __len__(self) -> int:
        return len(self.labels)


class EdgeMatch(Dataset[dict[str, Tensor]]):
    """Same-color vs opposite-color perfect matching, with random node IDs."""

    def __init__(self, num_samples: int, num_nodes: int, seed: int):
        if num_nodes < 4 or num_nodes % 4:
            raise ValueError("Edge match requires a positive multiple of four nodes")
        rng = torch.Generator().manual_seed(seed)
        self.labels = torch.arange(num_samples) % 2
        ids = torch.arange(num_nodes)
        colors = (ids >= num_nodes // 2).long()
        permutation = torch.rand(num_samples, num_nodes, generator=rng).argsort(1)
        self.node_features = torch.eye(2)[colors[permutation]]
        # Pair successive nodes within each color or across the two halves.
        partners = torch.where(
            self.labels[:, None].bool(), (ids + num_nodes // 2) % num_nodes, ids ^ 1
        )
        observed = partners.gather(1, permutation)
        self.adjacency = (observed[:, :, None] == permutation[:, None, :]).float()

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return {
            "node_features": self.node_features[idx],
            "adjacency": self.adjacency[idx],
            "labels": self.labels[idx],
        }

    def __len__(self) -> int:
        return len(self.labels)
