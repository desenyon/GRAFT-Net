"""Shared direct multi-horizon ridge forecasts, fitted on training windows only."""

import torch
from torch import Tensor

from graft_net.data.ett import ForecastWindows


def fit_ridge(training: ForecastWindows, *, centered: bool, penalty: float = 1000.0) -> Tensor:
    """Return (lookback, horizon) weights, pooling channels as examples.

    Form normal equations in float64 chunks to bound the working set. The
    sliding window view must stop at the last training target, even though the
    underlying series may also contain held-out observations.
    """
    if penalty <= 0:
        raise ValueError("Ridge penalty must be positive")
    length, horizon = training.context, training.horizon
    start, stop = training.origins.start - length, training.origins.stop + horizon - 1
    series = training.values[start:stop]
    gram = torch.eye(length, dtype=torch.float64) * penalty
    cross = torch.zeros(length, horizon, dtype=torch.float64)
    for chunk in series.unfold(0, length + horizon, 1).split(512):
        windows = chunk.reshape(-1, length + horizon).double()
        if centered:
            windows = windows - windows[:, :length].mean(-1, keepdim=True)
        x, y = windows.split([length, horizon], dim=-1)
        gram.addmm_(x.T, x)
        cross.addmm_(x.T, y)
    return torch.linalg.solve(gram, cross).float()


def ridge_forecast(inputs: Tensor, weights: Tensor, *, centered: bool) -> Tensor:
    offset = inputs.mean(1, keepdim=True) if centered else 0.0
    return ((inputs - offset).transpose(1, 2) @ weights).transpose(1, 2) + offset
