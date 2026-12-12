"""Verified FordA and IMDB-BINARY inputs with model-independent splits."""

from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Subset

from graft_net.data.download import verify_digest

FORD = "https://raw.githubusercontent.com/hfawaz/cd-diagram/1b48b4b2ff262de502757db357d1247d56fdc068/FordA"
GIN = "https://raw.githubusercontent.com/weihua916/powerful-gnns/9a2ce8ac3e99278307093a464a95caf0fb04b602"
FILES = {
    "FordA_TRAIN.tsv": (
        f"{FORD}/FordA_TRAIN.tsv",
        "f80f6df3336194b2d52bb29fc41c980e7f0a809c80a5c5b79121d74622e0a7de",
    ),
    "FordA_TEST.tsv": (
        f"{FORD}/FordA_TEST.tsv",
        "02a17aab8794822957f7d50e3f6904f10b7dfa5c858bbb2b8047c4b0c64bbefe",
    ),
    "graphs.zip": (
        f"{GIN}/dataset.zip",
        "644254dd26f66ad41f47f55aed2d31c20e8884c63629e6bf605e0f82aad76e99",
    ),
}
REAL_TASKS = {"forda": "sequence_classification", "imdb_binary": "graph_prediction"}


def sensor_features(values: Tensor) -> Tensor:
    if values.ndim != 2 or values.shape[1] != 500 or not torch.isfinite(values).all():
        raise ValueError("Expected 500 finite samples per record")
    windows = values.unfold(1, 100, 25)
    return torch.fft.rfft(windows * torch.hann_window(100), dim=-1).abs().log1p()


def graph_features(adj: Tensor) -> Tensor:
    """Structural features computed on each unpadded, undirected graph."""
    n = len(adj)
    deg = adj.sum(1)
    clustering = ((adj @ adj) * adj).sum(1) / (deg * (deg - 1)).clamp_min(1)
    return torch.stack(
        (deg.log1p(), deg / max(n - 1, 1), clustering, torch.full_like(deg, n).log()), 1
    )


class SensorSeries(Dataset[dict[str, Tensor]]):
    """500 observations per record, with fixed-width local spectral features."""

    def __init__(self, path: Path) -> None:
        with path.open() as file:
            records = torch.tensor([[float(v) for v in line.split()] for line in file])
        self.labels = (records[:, 0] > 0).long()
        self.inputs = sensor_features(records[:, 1:])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        return {"inputs": self.inputs[i], "labels": self.labels[i]}


def load_forda(directory: Path, split: str) -> Dataset:
    path = directory / ("FordA_TEST.tsv" if split == "test" else "FordA_TRAIN.tsv")
    verify_digest(path, FILES[path.name][1], "fetch_classification.py")
    data = SensorSeries(path)
    if split == "test":
        return data
    rng = torch.Generator().manual_seed(1337)
    indices = []
    for label in (0, 1):
        subset = torch.where(data.labels == label)[0]
        subset = subset[torch.randperm(len(subset), generator=rng)]
        n = max(1, len(subset) // 10)
        indices.extend((subset[:n] if split == "val" else subset[n:]).tolist())
    return Subset(data, indices)


class SocialGraphs(Dataset[dict[str, Tensor]]):
    """Graph labels and neighbor lists from the GIN benchmark archive."""

    def __init__(self, path: Path) -> None:
        with ZipFile(path) as archive:
            lines = iter(archive.read("dataset/IMDBBINARY/IMDBBINARY.txt").splitlines())
        self.samples = []
        groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for i in range(int(next(lines))):
            n, label = map(int, next(lines).split())
            adj = torch.zeros(n, n)
            for node in range(n):
                _, degree, *neighbors = map(int, next(lines).split())
                if len(neighbors) != degree:
                    raise ValueError("Invalid graph neighbor list")
                adj[node, neighbors] = 1
            groups[tuple(sorted(adj.sum(1).long().tolist()))].append(i)
            x = graph_features(adj)
            self.samples.append(
                {"node_features": x, "adjacency": adj, "labels": torch.tensor(label)}
            )
        # Equal sorted degree sequences stay together, including isomorphic copies.
        rng = torch.Generator().manual_seed(1337)
        keys = sorted(groups)
        self.parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        # Greedily match per-class totals without splitting a degree group.
        labels = torch.stack([sample["labels"] for sample in self.samples])
        totals = torch.bincount(labels, minlength=2)
        targets = totals * torch.tensor([[0.8], [0.1], [0.1]])
        counts = torch.zeros_like(targets)
        order = [keys[i] for i in torch.randperm(len(keys), generator=rng).tolist()]
        for key in sorted(order, key=lambda k: -len(groups[k])):
            group = groups[key]
            delta = torch.bincount(labels[group], minlength=2)
            change = (
                (counts + delta - targets).square() - (counts - targets).square()
            ) / targets.clamp_min(1)
            part = int(change.sum(1).argmin())
            self.parts[list(self.parts)[part]].extend(group)
            counts[part] += delta

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        return self.samples[i]


def collate_graphs(samples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Pad only to the largest graph in this batch and mark valid nodes."""
    x = pad_sequence([s["node_features"] for s in samples], batch_first=True)
    batch, n, _ = x.shape
    adj = x.new_zeros((batch, n, n))
    mask = torch.zeros(batch, n, dtype=torch.bool)
    for i, sample in enumerate(samples):
        count = len(sample["node_features"])
        mask[i, :count] = True
        adj[i, :count, :count] = sample["adjacency"]
    result = {"node_features": x, "adjacency": adj, "attention_mask": mask}
    if any("labels" in sample for sample in samples):
        result["labels"] = torch.stack([s["labels"] for s in samples])
    return result


def classification_data(directory: Path, name: str, split: str) -> Dataset:
    if split not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test")
    if name == "forda":
        return load_forda(directory, split)
    if name != "imdb_binary":
        raise ValueError("Unknown classification dataset")
    path = directory / "graphs.zip"
    verify_digest(path, FILES[path.name][1], "fetch_classification.py")
    graphs = SocialGraphs(path)
    return Subset(graphs, graphs.parts[split])
