"""Score multi-horizon forecasts by origin, lead time and channel."""

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from graft_net.data.ett import ForecastWindows
from graft_net.models.baselines.ridge import fit_ridge, ridge_forecast

Predictor = Callable[[Tensor], Tensor]


def references(training: ForecastWindows) -> dict[str, Predictor]:
    """Fit once on training data. No validation or test targets are passed to a fit."""
    horizon = training.horizon
    if training.context < 24:
        raise ValueError("Daily persistence requires at least 24 hours of history")
    raw = fit_ridge(training, centered=False)
    centered = fit_ridge(training, centered=True)
    return {
        "last": lambda x: x[:, -1:].expand(-1, horizon, -1),
        "daily": lambda x: x[:, -24:].repeat(1, (horizon + 23) // 24, 1)[:, :horizon],
        "ridge": lambda x: ridge_forecast(x, raw, centered=False),
        "centered_ridge": lambda x: ridge_forecast(x, centered, centered=True),
    }


@torch.inference_mode()
def score(predict: Predictor, windows: ForecastWindows, batch_size: int) -> dict[str, Any]:
    squared = torch.zeros(windows.horizon, windows.values.size(-1), dtype=torch.float64)
    absolute = torch.zeros_like(squared)
    for batch in DataLoader(windows, batch_size=batch_size, generator=torch.Generator()):
        prediction = predict(batch["inputs"])
        if prediction.shape != batch["targets"].shape or not torch.isfinite(prediction).all():
            raise ValueError("Expected finite forecasts matching target shape")
        error = prediction.double() - batch["targets"]
        squared += error.square().sum(0)
        absolute += error.abs().sum(0)
    squared /= len(windows)
    absolute /= len(windows)
    return {
        "mse": squared.mean().item(),
        "mae": absolute.mean().item(),
        "mse_by_channel": squared.mean(0).tolist(),
        "mse_by_lead": squared.mean(1).tolist(),
    }
