"""Forecast from the last complete hourly window of an ETT-format CSV."""

import argparse
import csv
from collections import deque
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor

from graft_net.data.ett import CHANNELS, DIGESTS, load_ett
from graft_net.data.series import read_series
from graft_net.eval.forecast import references, score
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.time_series_forecasting import TimeSeriesForecastingModel


def read_context(path: Path, context: int) -> tuple[datetime, Tensor]:
    with path.open(newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["date", *CHANNELS]:
            raise ValueError(f"Expected a date column followed by {CHANNELS}")
        rows = deque(reader, maxlen=context)
    if len(rows) != context or any(len(row) != len(CHANNELS) + 1 for row in rows):
        raise ValueError(f"Expected {context} complete hourly rows")
    times = [datetime.fromisoformat(row[0]) for row in rows]
    if any(b - a != timedelta(hours=1) for a, b in pairwise(times)):
        raise ValueError("Expected consecutive hourly timestamps")
    values = torch.tensor([[float(v) for v in row[1:]] for row in rows])
    if not torch.isfinite(values).all():
        raise ValueError("Expected finite observations")
    return times[-1], values


def write_predictions(
    output: Path,
    last: datetime,
    prediction: Tensor,
    columns: tuple[str, ...] = CHANNELS,
    step: timedelta = timedelta(hours=1),
) -> None:
    if not torch.isfinite(prediction).all():
        raise ValueError("Non-finite forecast")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", *columns])
        for lead, values in enumerate(prediction.tolist(), start=1):
            writer.writerow([last + step * lead, *values])


@torch.inference_mode()
def forecast(checkpoint: Path, source: Path, output: Path) -> None:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    task = saved["experiment_config"]["task"]
    columns = CHANNELS
    step = timedelta(hours=1)
    if task["dataset"] == "csv":
        series = read_series(source)
        columns = tuple(task["columns"])
        step = timedelta(seconds=task["step_seconds"])
        if (
            columns != series.columns
            or step != series.step
            or len(series.values) < task["context_len"]
        ):
            raise ValueError("Expected training columns, cadence and enough context")
        last, raw = series.last, series.values[-task["context_len"] :].float()
    elif task["dataset"] in DIGESTS:
        last, raw = read_context(source, task["context_len"])
    else:
        raise ValueError("Expected an ETT or CSV checkpoint")
    model = TimeSeriesForecastingModel(cfg=GraftNetConfig(**saved["model_config"]))
    model.load_state_dict(saved["model_state"])
    model.eval()
    if "normalization" in saved:
        mean, scale = saved["normalization"]
    else:
        data = load_ett(
            Path(task["data_dir"]), task["dataset"], task["context_len"], task["horizon"]
        )
        mean, scale = data.mean, data.scale
    inputs = ((raw - mean) / scale).unsqueeze(0)
    prediction = model({"inputs": inputs})["predictions"][0] * scale + mean
    write_predictions(output, last, prediction, columns, step)


@torch.inference_mode()
def forecast_ridge(dataset: str, directory: Path, source: Path, output: Path) -> str:
    """Choose centering by validation MSE with the study's fixed context and horizon."""
    last, raw = read_context(source, 336)
    data = load_ett(directory, dataset, 336, 96)
    predictors = references(data.train)
    selected = min(
        ("ridge", "centered_ridge"), key=lambda name: score(predictors[name], data.val, 128)["mse"]
    )
    inputs = ((raw - data.mean) / data.scale).unsqueeze(0)
    prediction = predictors[selected](inputs)[0] * data.scale + data.mean
    write_predictions(output, last, prediction)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    methods = parser.add_mutually_exclusive_group(required=True)
    methods.add_argument("--checkpoint", type=Path)
    methods.add_argument("--ridge", choices=list(DIGESTS))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.ridge:
        print(forecast_ridge(args.ridge, args.data_dir, args.source, args.output))
    else:
        forecast(args.checkpoint, args.source, args.output)
