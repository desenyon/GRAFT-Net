"""Fit on a CSV prefix, replay past forecasts and write new point and interval predictions."""

import argparse
import csv
from pathlib import Path

import torch

from graft_net.data.ett import ForecastWindows
from graft_net.data.series import read_series
from graft_net.models.adaptive import EXPERTS, ForecastBank, issue
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.time_series_forecasting import TimeSeriesForecastingModel


@torch.inference_mode()
def predict(
    source: Path,
    output: Path,
    *,
    context: int = 336,
    horizon: int = 96,
    period: int = 24,
    train_end: int | None = None,
    coverage: float = 0.9,
    checkpoint: Path | None = None,
) -> dict:
    series = read_series(source)
    values = series.values
    model = None
    calibration_start = 0
    neural_name = "neural"
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        task = saved["experiment_config"]["task"]
        if task["dataset"] != "csv" or task["prefix_sha256"] != series.prefix_digest(
            task["val_end"]
        ):
            raise ValueError("Expected unchanged CSV history through the end of validation")
        calibration_start = task["val_end"]
        context, horizon, train_end = task["context_len"], task["horizon"], task["train_end"]
        model = TimeSeriesForecastingModel(cfg=GraftNetConfig(**saved["model_config"]))
        model.load_state_dict(saved["model_state"])
        model.eval()
        neural_name = model.cfg.model_name + ("_ridge" if model.cfg.ridge_skip else "")
    end = len(values) * 7 // 10 if train_end is None else train_end
    if end < context + horizon or end + horizon > len(values):
        raise ValueError("Need context plus horizon for training and a separate calibration period")
    scale, mean = torch.std_mean(values[:end], dim=0, correction=0)
    scale = scale.masked_fill(scale == 0, 1)
    x = ((values - mean) / scale).float()
    bank = ForecastBank.fit(ForecastWindows(x, context, end, context, horizon), period)
    # Keep two full feedback histories plus delay, aligned to the final refresh.
    history = 28 * period
    replay = min(
        (len(x) - max(end, calibration_start)) // period * period,
        2 * (history + ((horizon + period - 1) // period) * period),
    )
    start = len(x) - replay
    inputs = x[start - context :].unfold(0, context, 1).transpose(1, 2)
    candidates = []
    for batch in inputs.split(128):
        predictions = bank.predict(batch)
        if model is not None:
            neural = model({"inputs": batch})["predictions"]
            predictions = torch.cat((predictions, neural.unsqueeze(-1)), -1)
        candidates.append(predictions)
    out = issue(torch.cat(candidates), x[start:], update=period, history=history, coverage=coverage)
    point = out.point[-1] * scale + mean
    radius = out.radius[-1] * scale
    if not torch.isfinite(point).all() or not torch.isfinite(radius).all():
        raise ValueError("Insufficient finite residuals for this interval level")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "channel", "prediction", "lower", "upper", "nominal_coverage"])
        for lead in range(horizon):
            for j, name in enumerate(series.columns):
                center, width = point[lead, j].item(), radius[lead, j].item()
                writer.writerow(
                    [
                        series.last + (lead + 1) * series.step,
                        name,
                        center,
                        center - width,
                        center + width,
                        coverage,
                    ]
                )
    names = (*EXPERTS, neural_name) if model is not None else EXPERTS
    return {
        "train_rows": end,
        "history_rows": replay,
        "weights": {
            name: dict(zip(names, row, strict=True))
            for name, row in zip(series.columns, out.weights[-1].tolist(), strict=True)
        },
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=336)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--train-end", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--coverage", type=float, default=0.9)
    print(json.dumps(predict(**vars(parser.parse_args())), indent=2))
