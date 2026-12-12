"""Chronology, closed-form baselines and checkpoint reconstruction without downloads."""

import hashlib
from pathlib import Path

import pytest
import torch

from graft_net.data.ett import CHANNELS, DIGESTS, chronological_splits, verify
from graft_net.models.baselines.ridge import fit_ridge, ridge_forecast
from graft_net.train.trainer import Trainer
from tests.integration.test_experiment_factory import compose_test_config


def test_origins_have_disjoint_targets_and_train_only_scaling():
    series = torch.arange(36.0).reshape(-1, 1)
    changed = series.clone()
    changed[20:] += 1000
    a, b = [chronological_splits(s, 6, 4, (20, 28, 36)) for s in (series, changed)]
    assert [len(a.train), len(a.val), len(a.test)] == [11, 5, 5]
    assert a.mean.item() == 9.5
    assert a.val.origins == range(20, 25)
    assert a.test.origins == range(28, 33)
    torch.testing.assert_close(a.val[0]["inputs"], b.val[0]["inputs"])
    torch.testing.assert_close(a.train[-1]["targets"], a.val[0]["inputs"][-4:])
    torch.testing.assert_close(a.val[-1]["targets"], a.test[0]["inputs"][-4:])
    torch.testing.assert_close(
        fit_ridge(a.train, centered=False), fit_ridge(b.train, centered=False)
    )
    with pytest.raises(ValueError, match="Insufficient"):
        chronological_splits(series, 6, 9, (20, 28, 36))


@pytest.mark.parametrize("centered", [True, False])
def test_ridge_matches_explicit_training_solution(centered):
    data = chronological_splits(torch.randn(80, 3), 7, 3, (50, 60, 80))
    samples = torch.stack([torch.cat([row["inputs"], row["targets"]]) for row in data.train])
    x, y = samples.transpose(1, 2).reshape(-1, 10).double().split([7, 3], -1)
    if centered:
        offset = x.mean(-1, keepdim=True)
        x, y = x - offset, y - offset
    expected = torch.linalg.solve(x.T @ x + 3 * torch.eye(7), x.T @ y)
    actual = fit_ridge(data.train, centered=centered, penalty=3)
    torch.testing.assert_close(expected.float(), actual)


def test_verify_missing_or_corrupt_file(tmp_path):
    path = tmp_path / "ETTh1.csv"
    with pytest.raises(FileNotFoundError):
        verify(path, "ETTh1")
    path.write_text("truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(path, "ETTh1")


@pytest.fixture
def local_ett(tmp_path, monkeypatch):
    path = tmp_path / "ETTh1.csv"
    path.write_text(
        "date,"
        + ",".join(CHANNELS)
        + "\n"
        + "".join(
            f"{t}," + ",".join(str((t + j) % 23) for j in range(7)) + "\n" for t in range(14400)
        )
    )
    monkeypatch.setitem(DIGESTS, "ETTh1", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_ett_forecast_best_and_resume(tmp_path: Path, local_ett):
    cfg = compose_test_config(
        tmp_path,
        [
            "task=ett",
            f"task.data_dir={tmp_path}",
            "task.context_len=24",
            "task.horizon=3",
            "compute.batch_size=512",
            "model=efficient",
            "model.ridge_skip=true",
            "model.num_layers=1",
        ],
    )
    trainer = Trainer.from_config(cfg)
    batch = next(iter(trainer.val_loader))
    model = trainer.model.eval()
    with torch.inference_mode():
        prediction = model({"inputs": batch["inputs"]})["predictions"]
        expected = ridge_forecast(batch["inputs"], model.ridge_weights, centered=True)
        torch.testing.assert_close(prediction, expected)
        assert prediction.shape == (512, 3, 7)
    history = trainer.train(2)
    restored = Trainer.from_checkpoint(tmp_path / "best.pt")
    assert restored.evaluate()["val/mse"] == min(history["val/mse"])
    assert restored.evaluate("test")["test/mae"] >= 0
    with pytest.raises(ValueError, match="evaluation_split"):
        restored.evaluate("train")
    local_ett.write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        Trainer.from_checkpoint(tmp_path / "best.pt")


def test_study_restores_best_and_records_true_variants(local_ett, tmp_path):
    from hydra import compose, initialize_config_dir
    from scripts.run_forecast_study import study

    from tests.integration.test_experiment_factory import CONFIGS

    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        cfg = compose(
            "forecast_study",
            overrides=[
                f"output_dir={tmp_path}",
                f"task.data_dir={tmp_path}",
                "task.context_len=24",
                "task.horizon=2",
                "compute.batch_size=512",
                "training.num_epochs=1",
                "study.datasets=[ETTh1]",
                "study.seeds=[42]",
                "study.variants=[graft_ridge,no_utility]",
            ],
        )
    result = study(cfg)["results"]["ETTh1"]
    assert result["origins"] == [8615, 2879, 2879]
    assert len(result["runs"]) == 6
    for row in result["runs"]:
        assert len(row["test"]["mse_by_lead"]) == 2
        assert len(row["test"]["mse_by_channel"]) == 7
        if row["seed"] is not None:
            model_path = tmp_path / "ETTh1" / row["variant"] / "42" / "best.pt"
            saved = torch.load(model_path, weights_only=True)
            assert saved["model_config"]["ridge_skip"]
            assert (saved["model_config"]["lambda_grad"] > 0) == (row["variant"] == "graft_ridge")
            trainer = Trainer.from_checkpoint(model_path)
            assert trainer.evaluate("test")["test/mse"] == pytest.approx(row["test"]["mse"])
    cfg.study.seeds = [1, 1]
    with pytest.raises(ValueError, match="unique"):
        study(cfg)


def test_portable_ett_forecast_without_training_file(tmp_path, local_ett):
    from datetime import datetime, timedelta

    from scripts.forecast import forecast, read_context

    cfg = compose_test_config(
        tmp_path,
        [
            "task=ett",
            f"task.data_dir={tmp_path}",
            "task.context_len=24",
            "task.horizon=3",
            "model=efficient",
            "model.ridge_skip=true",
        ],
    )
    trainer = Trainer.from_config(cfg)
    checkpoint = trainer.save_checkpoint()
    local_ett.unlink()
    source, output = tmp_path / "new.csv", tmp_path / "forecast.csv"
    start = datetime(2025, 1, 1)
    header = "date," + ",".join(CHANNELS) + "\n"
    source.write_text(
        header + "".join(f"{start + timedelta(hours=t)}" + ",5" * 7 + "\n" for t in range(24))
    )
    forecast(checkpoint, source, output)
    last, pred = read_context(output, 3)
    assert last == start + timedelta(hours=26)
    torch.testing.assert_close(pred, torch.full((3, 7), 5.0))
    with pytest.raises(FileExistsError):
        forecast(checkpoint, source, output)
    source.write_text(header + (f"{start}" + ",5" * 7 + "\n") * 24)
    with pytest.raises(ValueError, match="consecutive"):
        forecast(checkpoint, source, tmp_path / "bad.csv")
