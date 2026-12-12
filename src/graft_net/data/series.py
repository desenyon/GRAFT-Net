"""Schema-checked, regular, multivariate CSV series for training and prediction."""

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import torch
from omegaconf import DictConfig
from torch import Tensor

from graft_net.data.ett import ForecastSplits, chronological_splits


@dataclass
class Series:
    columns: tuple[str, ...]
    last: datetime
    step: timedelta
    values: Tensor
    digest: str

    def prefix_digest(self, rows: int) -> str:
        """Bind adaptive updates to the original training and validation history."""
        if not 0 < rows <= len(self.values):
            raise ValueError("Missing training or validation history")
        first = self.last - (len(self.values) - 1) * self.step
        metadata = repr((self.columns, first.isoformat(), self.step.total_seconds())).encode()
        digest = hashlib.sha256(metadata)
        digest.update(self.values[:rows].contiguous().numpy().tobytes())
        return digest.hexdigest()


def read_series(path: Path) -> Series:
    raw = path.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader, [])
    if (
        len(header) < 2
        or header[0] != "date"
        or len(set(header)) != len(header)
        or any(not s.strip() for s in header)
    ):
        raise ValueError("Use a date column followed by distinct, named numeric columns")
    rows = []
    previous = None
    step = None
    for i, row in enumerate(reader, 2):
        if len(row) != len(header):
            raise ValueError(f"Wrong field count on row {i}")
        moment = datetime.fromisoformat(row[0])
        if previous is not None:
            delta = moment - previous
            if delta <= timedelta(0) or (step is not None and step != delta):
                raise ValueError(f"Expected strictly increasing regular timestamps at row {i}")
            step = delta
        previous = moment
        rows.append([float(v) for v in row[1:]])
    if step is None or previous is None:
        raise ValueError("At least two observations required")
    values = torch.tensor(rows, dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("CSV values must be finite")
    return Series(tuple(header[1:]), previous, step, values, hashlib.sha256(raw).hexdigest())


def csv_splits(task: DictConfig) -> ForecastSplits:
    series = read_series(Path(task.path))
    if task.sha256 is not None and task.sha256 != series.digest:
        raise ValueError("CSV SHA-256 differs from the training checkpoint")
    n = len(series.values)
    if task.train_end is None:
        task.train_end = n * 7 // 10
    if task.val_end is None:
        task.val_end = n * 85 // 100
    task.prefix_sha256 = series.prefix_digest(task.val_end)
    task.columns = list(series.columns)
    task.sha256 = series.digest
    task.step_seconds = series.step.total_seconds()
    return chronological_splits(
        series.values, task.context_len, task.horizon, (task.train_end, task.val_end, n)
    )
