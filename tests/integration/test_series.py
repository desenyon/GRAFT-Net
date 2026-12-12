"""Portable custom forecasting, updated histories and schema errors."""

import csv
from datetime import datetime, timedelta

import pytest
from scripts.adaptive_forecast import predict
from scripts.forecast import forecast

from graft_net.data.series import read_series
from graft_net.train.trainer import Trainer
from tests.integration.test_experiment_factory import compose_test_config


def test_csv_round_trip_and_append_only_replay(tmp_path):
    path = tmp_path / "measurements.csv"
    start = datetime(2026, 1, 1)
    lines = [f"{start + timedelta(minutes=15 * i)},{i % 4},42\n" for i in range(401)]
    path.write_text("date,wind,constant\n" + "".join(lines[:-1]))
    cfg = compose_test_config(
        tmp_path,
        [
            "task=csv",
            f"task.path={path}",
            "task.horizon=4",
            "task.context_len=16",
            "model=efficient",
            "model.ridge_skip=true",
            "compute.batch_size=64",
        ],
    )
    trainer = Trainer.from_config(cfg)
    trainer.train(1)
    checkpoint = trainer.save_checkpoint()
    assert Trainer.from_checkpoint(checkpoint).evaluate("test")["test/mae"] >= 0
    with path.open("a") as f:
        f.write(lines[-1])
    point = tmp_path / "point.csv"
    forecast(checkpoint, path, point)
    assert read_series(point).columns == ("wind", "constant")
    assert read_series(point).last == start + timedelta(minutes=15 * 404)
    bands = tmp_path / "bands.csv"
    info = predict(path, bands, checkpoint=checkpoint, period=4)
    assert sum(info["weights"]["wind"].values()) == pytest.approx(1)
    assert info["history_rows"] <= 61
    with bands.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert all(float(r["lower"]) <= float(r["prediction"]) <= float(r["upper"]) for r in rows)
    with pytest.raises(ValueError, match="SHA-256"):
        Trainer.from_checkpoint(checkpoint)
    path.write_text(path.read_text().replace(",42", ",77", 1))
    with pytest.raises(ValueError, match="unchanged"):
        predict(path, tmp_path / "other.csv", checkpoint=checkpoint, period=4)


@pytest.mark.parametrize(
    "raw",
    [
        "date,t,t\n",
        "date,v\n2026-01-01,nan\n2026-01-02,1\n",
        "date,v\n2026-01-02,3\n2026-01-01,2\n",
        "date,v\n2026-01-01,1\n2026-01-02,2\n2026-01-04,3\n",
    ],
)
def test_rejects_bad_data(tmp_path, raw):
    path = tmp_path / "bad.csv"
    path.write_text(raw)
    with pytest.raises(ValueError):
        read_series(path)
