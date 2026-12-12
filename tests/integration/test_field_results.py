"""Offline consistency checks on the published out-of-sample experiments."""

import json
import math
from pathlib import Path
from statistics import mean, stdev

import pytest

from graft_net.data.classification import FILES
from graft_net.data.ett import DIGESTS


def read_study(name):
    directory = Path(__file__).resolve().parents[2] / "docs" / "results"
    result = json.loads((directory / f"{name}.json").read_text())
    assert result["environment"]["git_dirty"] is False
    assert len(result["environment"]["git_commit"]) == 40
    return result


def test_adaptive_forecasting_evidence():
    study = read_study("adaptive")
    assert study["dataset_sha256"] == DIGESTS
    assert set(study["results"]) == set(DIGESTS)
    for horizons in study["results"].values():
        assert set(map(int, horizons)) == {24, 96, 192, 336, 720}
        for horizon, row in horizons.items():
            assert row["selected_ridge"] == (
                "centered" if row["validation_mse"][0] <= row["validation_mse"][1] else "raw"
            )
            for period, length in (("test", 2880), ("tail", 3020)):
                record = row[period]
                assert record["origins"] == length - int(horizon) + 1
                assert record["block"] == max(168, int(horizon))
                weights = record["mean_weights"]
                assert min(weights.values()) >= 0
                assert sum(weights.values()) == pytest.approx(1.0)
                models = record["models"]
                assert set(models) == {"ridge", "graft_ridge", "adaptive_linear", "adaptive"}
                for result in models.values():
                    assert len(result["mse_by_channel"]) == 7
                    assert result["mse"] == pytest.approx(mean(result["mse_by_channel"]))
                    assert result["delta"] == pytest.approx(
                        result["mse"] - models["ridge"]["mse"], abs=3e-7
                    )
                    assert result["paired_95"][0] <= result["paired_95"][1]
                    assert 0 <= result["mae"] <= math.sqrt(result["mse"])
                adaptive = models["adaptive"]
                assert 0 <= adaptive["coverage"] <= 1
                assert adaptive["interval_score"] >= adaptive["width"] > 0


@pytest.mark.parametrize("study_name", ["classification", "ablations"])
def test_classification_evidence(study_name):
    study = read_study(study_name)
    assert study["files"] == {k: list(v) for k, v in FILES.items()}
    assert set(study["results"]) == {"forda", "imdb_binary"}
    for variants in study["results"].values():
        assert len(variants) == (6 if study_name == "ablations" else 2)
        for name, report in variants.items():
            runs = report["runs"]
            assert [run["seed"] for run in runs] == [17, 42, 73]
            accuracy = [run["test/accuracy"] for run in runs]
            assert report["mean_accuracy"] == pytest.approx(mean(accuracy))
            assert report["sd_accuracy"] == pytest.approx(stdev(accuracy))
            for run in runs:
                assert 1 <= run["validation_epoch"] <= study["epochs"]
                for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                    assert 0 <= run["test/" + metric] <= 1
                if study_name == "ablations" and name != "dense_ffn":
                    routing = run["routing"]
                    assert sum(routing["load"]) == pytest.approx(1.0)
                    assert 1 <= routing["effective_experts"] <= len(routing["load"])
                    assert 0 <= routing["top1_agreement"] <= routing["topk_recall"] <= 1
