"""Delay-aware forecasting with a regularized mixture and rolling residual bands."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from graft_net.data.ett import ForecastWindows
from graft_net.models.baselines.ridge import fit_ridge, ridge_forecast

EXPERTS = ("centered", "raw", "short", "individual", "daily_mean", "last")


@dataclass
class ForecastBank:
    """Fixed linear and seasonal candidates. All fit statistics use the prefix."""

    centered: Tensor
    raw: Tensor
    short: Tensor
    individual: Tensor
    period: int

    @classmethod
    def fit(cls, train: ForecastWindows, period: int = 24) -> "ForecastBank":
        length, horizon = train.context, train.horizon
        if period < 1 or length < period or length % period:
            raise ValueError("Context must contain whole seasonal periods")
        values = train.values
        short = min(length, 4 * period)
        recent = ForecastWindows(values, short, len(values), short, horizon)
        pooled = fit_ridge(train, centered=True)
        # Penalize deviations from the pooled coefficients separately per channel.
        series = values.unfold(0, length + horizon, 1).transpose(0, 1).double()
        series = series - series[..., :length].mean(-1, keepdim=True)
        x, y = series.split([length, horizon], -1)
        gram = x.mT @ x + torch.eye(length, dtype=x.dtype) * 500
        individual = torch.linalg.solve(gram, x.mT @ y + 500 * pooled.double())
        return cls(
            pooled,
            fit_ridge(train, centered=False),
            fit_ridge(recent, centered=True),
            individual.float(),
            period,
        )

    def predict(self, x: Tensor) -> Tensor:
        length, horizon = self.centered.shape
        mean = x.mean(1, keepdim=True)
        individual = torch.bmm((x - mean).permute(2, 0, 1), self.individual).permute(1, 2, 0) + mean
        seasonal = x.unflatten(1, (length // self.period, self.period)).mean(1)
        return torch.stack(
            (
                ridge_forecast(x, self.centered, centered=True),
                ridge_forecast(x, self.raw, centered=False),
                ridge_forecast(x[:, -len(self.short) :], self.short, centered=True),
                individual,
                seasonal[:, torch.arange(horizon) % self.period],
                x[:, -1:].expand(-1, horizon, -1),
            ),
            dim=-1,
        )


def _simplex(x: Tensor) -> Tensor:
    """Euclidean projection onto nonnegative weights summing to one."""
    sorted_x = x.sort(descending=True).values
    boundary = (sorted_x.cumsum(-1) - 1) / torch.arange(1, x.size(-1) + 1, device=x.device)
    return (x - boundary.amax(-1, keepdim=True)).clamp_min(0)


def route(cov: Tensor, shrink: float = 0.1) -> Tensor:
    """Minimize past MSE per channel with a quadratic prior on centered ridge."""
    # Centering removes the component
    # shared by all forecasts from the curvature of the constrained problem.
    linear = cov[..., 0] - cov[..., :1, 0]
    gram = cov - cov[..., :1, :] - linear.unsqueeze(-1)
    penalty = shrink * cov[..., :1, 0].clamp_min(1e-8)
    step = 1 / (gram.diagonal(dim1=1, dim2=2).sum(-1, keepdim=True) + penalty)
    prior = torch.zeros_like(linear)
    prior[:, 0] = 1
    weights = prior
    point = prior
    for i in range(48):
        gradient = (gram @ point.unsqueeze(-1)).squeeze(-1) + linear + penalty * (point - prior)
        updated = _simplex(point - step * gradient)
        point = updated + i / (i + 3) * (updated - weights)
        weights = updated
    return weights.float()


@dataclass
class Issued:
    point: Tensor
    radius: Tensor
    weights: Tensor


def issue(
    candidates: Tensor,
    observations: Tensor,
    *,
    update: int = 24,
    history: int = 672,
    coverage: float = 0.9,
    shrink: float = 0.1,
) -> Issued:
    """Forecast in chronological order, with zero access to pending outcomes.

    candidates[i] forecasts observations[i:i+h]. The final origin may refer
    to a completely unseen horizon. Infinite early radii mark warm-up.
    """
    count, horizon, channels, experts = candidates.shape
    if not (0 < coverage < 1 and history > 0 and update > 0 and shrink > 0):
        raise ValueError("Invalid history, update, coverage or shrinkage")
    if observations.ndim != 2 or observations.size(1) != channels or len(observations) < count - 1:
        raise ValueError("One observation per elapsed origin is required")
    point = candidates.new_empty((count, horizon, channels))
    radius = torch.full_like(point, float("inf"))
    weights = candidates.new_zeros((count, channels, experts))
    weights[:, :, 0] = 1
    # Store sufficient statistics for the rolling fit, one matrix per origin.
    moments = torch.empty((count, channels, experts, experts), dtype=torch.float64)
    released = 0
    for start in range(0, count, update):
        end = min(start + update, count)
        # The most recent eligible origin is start-horizon, inclusive.
        stop = start - horizon + 1
        first = max(0, stop - history)
        if stop > first:
            observed = observations[first:start].unfold(0, horizon, 1).transpose(1, 2)
            begin = max(released, first)
            new_errors = (
                (candidates[begin:stop] - observed[begin - first :, ..., None])
                .transpose(1, 2)
                .double()
            )
            moments[begin:stop] = new_errors.mT @ new_errors / horizon
            released = stop
            weights[start:end] = route(moments[first:stop].mean(0), shrink)
            residual = (point[first:stop] - observed).abs()
            rank = math.ceil((len(residual) + 1) * coverage)
            if rank <= len(residual):
                radius[start:end] = residual.kthvalue(rank, dim=0).values
        point[start:end] = (candidates[start:end] * weights[start:end, None]).sum(-1)
    return Issued(point, radius, weights)
