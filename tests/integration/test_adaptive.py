"""Time-order and numerical contracts for the adaptive mixture."""

import pytest
import torch

from graft_net.data.ett import chronological_splits
from graft_net.eval.backtest import compare, paired_interval
from graft_net.models.adaptive import ForecastBank, issue, route


def test_perturbing_every_pending_label_preserves_issued_forecasts():
    torch.manual_seed(19)
    candidates = torch.randn(100, 8, 2, 4)
    target = torch.randn(110, 2)
    issued = issue(candidates, target, update=3, history=23)
    # Origin 60 has seen labels through 59. Both future labels and
    # downstream forecasts may change arbitrarily after it.
    target[60:] += 999
    candidates[61:] *= -10
    changed = issue(candidates, target, update=3, history=23)
    for key in ("point", "radius", "weights"):
        torch.testing.assert_close(
            getattr(changed, key)[:61], getattr(issued, key)[:61], atol=0, rtol=0
        )
    assert not torch.equal(changed.point[70:], issued.point[70:])
    assert torch.isfinite(issued.radius[60:]).all()
    assert (issued.weights >= 0).all()
    torch.testing.assert_close(issued.weights.sum(-1), torch.ones(100, 2))


def test_delay_boundary_and_realized_residuals():
    candidates = torch.zeros(12, 3, 1, 2)
    candidates[..., 1] = 1
    out = issue(candidates, torch.ones(11, 1), update=1, history=4, coverage=0.5)
    assert (out.point[:3] == 0).all()
    assert out.point[3].min() > 0.8
    assert torch.equal(out.radius[3], torch.ones(3, 1))
    assert out.radius[-1].max() < 0.2
    with pytest.raises(ValueError, match="elapsed"):
        issue(candidates, torch.ones(10, 1))


def test_route_matches_two_expert_solution_and_zero_variance():
    covariance = torch.tensor(
        [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], dtype=torch.float64
    )
    # Both weights move, so the objective for second weight t is (1-t)^2 + 0.5*t^2.
    weights = route(covariance, shrink=0.25)
    torch.testing.assert_close(weights, torch.tensor([[1 / 3, 2 / 3], [1.0, 0.0]]))


def test_multiscale_candidates_and_paired_resampling():
    data = chronological_splits(torch.randn(300, 3), 48, 12, (200, 250, 300))
    bank = ForecastBank.fit(data.train)
    x = torch.stack([item["inputs"] for item in data.test])
    y = bank.predict(x)
    assert y.shape == (39, 12, 3, 6)
    torch.testing.assert_close(y[..., 5], x[:, -1:].expand(-1, 12, -1))
    torch.testing.assert_close(y[..., 4], (x[:, :12] + x[:, 24:36]) / 2)
    assert paired_interval(torch.full((379,), -2.0), 168) == [-2.0, -2.0]
    truth = torch.zeros(379, 12, 3)
    stats = compare(truth, {"ridge": truth + 2, "adaptive": truth}, truth + 1)
    assert stats["models"]["adaptive"]["paired_95"] == [-4.0, -4.0]
    assert stats["models"]["adaptive"]["coverage"] == 1
