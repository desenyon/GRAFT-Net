"""Keep the public evidence auditable without downloading the training data."""

import json
from pathlib import Path
from statistics import mean

import pytest
from scripts.run_forecast_study import summarize

from graft_net.data.ett import CHANNELS, DIGESTS


def test_published_study_is_complete_and_internally_consistent():
    path = Path(__file__).resolve().parents[2] / "docs" / "results" / "ett-study.json"
    study = json.loads(path.read_text())
    assert study["environment"]["git_dirty"] is False
    assert tuple(study["channels"]) == CHANNELS
    assert set(study["results"]) == set(DIGESTS)
    for name, result in study["results"].items():
        assert result["sha256"] == DIGESTS[name]
        assert result["origins"] == [8209, 2785, 2785]
        rows = result["runs"]
        assert len(rows) == 22
        assert result["summary"] == summarize(rows)
        for variant in study["config"]["study"]["variants"]:
            assert {row["seed"] for row in rows if row["variant"] == variant} == {17, 42, 73}
        for row in rows:
            scores = row["test"]
            assert len(scores["mse_by_lead"]) == 96
            assert len(scores["mse_by_channel"]) == 7
            for key in ("mse_by_channel", "mse_by_lead"):
                assert mean(scores[key]) == pytest.approx(scores["mse"])
