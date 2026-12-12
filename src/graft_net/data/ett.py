"""Verified hourly ETT files and rolling origins with disjoint target periods."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

SOURCE = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small"
DIGESTS = {
    "ETTh1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
}
CHANNELS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")


def verify(path: Path, name: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python scripts/fetch_ett.py first.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"SHA-256 mismatch for {path}")


class ForecastWindows(Dataset[dict[str, Tensor]]):
    """Stride-one windows sharing storage, indexed by start of forecast."""

    def __init__(self, values: Tensor, start: int, end: int, context: int, horizon: int):
        if not (0 < context <= start and 0 < horizon <= end - start and end <= len(values)):
            raise ValueError("Insufficient history or target period for context and horizon")
        self.values = values[:end]
        self.normalization: tuple[Tensor, Tensor] | None = None
        self.origins = range(start, end - horizon + 1)
        self.context = context
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        origin = self.origins[index]
        return {
            "inputs": self.values[origin - self.context : origin],
            "targets": self.values[origin : origin + self.horizon],
        }


@dataclass
class ForecastSplits:
    train: ForecastWindows
    val: ForecastWindows
    test: ForecastWindows
    mean: Tensor
    scale: Tensor


def chronological_splits(
    values: Tensor, context: int, horizon: int, ends: tuple[int, int, int]
) -> ForecastSplits:
    train, val, test = ends
    if values.ndim != 2 or not torch.isfinite(values[:test]).all():
        raise ValueError("Expected finite time x channel observations")
    scale, mean = torch.std_mean(values[:train].double(), dim=0, correction=0)
    scale = scale.masked_fill(scale == 0, 1)
    normalized = ((values[:test] - mean) / scale).float()
    training = ForecastWindows(normalized, context, train, context, horizon)
    training.normalization = mean.float(), scale.float()
    return ForecastSplits(
        training,
        ForecastWindows(normalized, train, val, context, horizon),
        ForecastWindows(normalized, val, test, context, horizon),
        mean.float(),
        scale.float(),
    )


def load_ett(directory: Path, name: str, context: int, horizon: int) -> ForecastSplits:
    if name not in DIGESTS:
        raise ValueError(f"Expected one of {tuple(DIGESTS)}")
    path = directory / f"{name}.csv"
    verify(path, name)
    with path.open(newline="") as file:
        reader = csv.reader(file)
        if next(reader) != ["date", *CHANNELS]:
            raise ValueError("Unexpected ETT columns")
        rows = [[float(v) for v in row[1:]] for row in reader]
    # Conventional 12/4/4 30-day months. Ignore the remainder.
    return chronological_splits(
        torch.tensor(rows, dtype=torch.float64), context, horizon, (8640, 11520, 14400)
    )
