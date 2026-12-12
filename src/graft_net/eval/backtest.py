"""Time-ordered point errors, marginal intervals and paired block resampling."""

from typing import Any

import torch
from torch import Tensor


def paired_interval(
    delta: Tensor, block: int, samples: int = 2000, seed: int = 1337
) -> list[float]:
    """Circular moving-block bootstrap for a difference in per-origin losses."""
    if delta.ndim != 1 or not 0 < block <= len(delta) or samples < 2:
        raise ValueError("Invalid loss vector, block size or sample count")
    size = len(delta)
    rng = torch.Generator().manual_seed(seed)
    full, tail = divmod(size, block)
    # Prefix sums avoid building an entire resampled loss vector for each draw.
    prefix = torch.cat([delta.new_zeros(1), delta, delta]).double().cumsum(0)
    starts = torch.randint(size, (samples, full + 1), generator=rng)
    sums = prefix[starts[:, :full] + block] - prefix[starts[:, :full]]
    last = prefix[starts[:, -1] + tail] - prefix[starts[:, -1]]
    draws = (sums.sum(-1) + last) / size
    return torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()


def compare(
    target: Tensor, predictions: dict[str, Tensor], radius: Tensor, coverage: float = 0.9
) -> dict[str, Any]:
    """Compare to one prespecified reference. Negative MSE differences favor the candidate."""
    if not torch.isfinite(radius).all() or (radius < 0).any() or radius.shape != target.shape:
        raise ValueError("Calibration needs more observed history")
    if not torch.isfinite(target).all() or not 0 < coverage < 1:
        raise ValueError("Expected finite targets and valid coverage")
    block = max(168, target.size(1))
    reference = (predictions["ridge"] - target).square().mean((1, 2))
    result: dict[str, Any] = {}
    for name, value in predictions.items():
        if value.shape != target.shape or not torch.isfinite(value).all():
            raise ValueError("Invalid forecast")
        error = (value - target).abs()
        squared = error.square()
        mse = squared.mean((1, 2))
        row = {
            "mse": mse.mean().item(),
            "mae": error.mean().item(),
            "mse_by_channel": squared.mean((0, 1)).tolist(),
            "delta": (mse - reference).mean().item(),
            "paired_95": paired_interval(mse - reference, block),
        }
        if name == "adaptive":
            row.update(
                coverage=(error <= radius).float().mean().item(),
                width=2 * radius.mean().item(),
                interval_score=(2 * radius + 2 / (1 - coverage) * (error - radius).relu())
                .mean()
                .item(),
            )
        result[name] = row
    return {"origins": len(target), "block": block, "models": result}
