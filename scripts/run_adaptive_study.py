"""Prequential hourly ETT comparison with a second, previously unused test period."""

import argparse
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from graft_net.data.ett import DIGESTS, chronological_splits, read_ett
from graft_net.eval.backtest import compare
from graft_net.experiments import environment
from graft_net.models.adaptive import EXPERTS, ForecastBank, issue
from graft_net.train.trainer import Trainer


def evaluate(name: str, horizon: int, directory: Path, output: Path) -> dict:
    length = 336
    values = read_ett(directory, name)
    data = chronological_splits(values, length, horizon, (8640, 11520, len(values)))
    # Predeclare one epoch for every horizon. No test or validation model selection.
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
    ):
        cfg = compose(
            "forecast_study",
            overrides=[
                f"task.dataset={name}",
                f"task.horizon={horizon}",
                "training.num_epochs=1",
                "model.ridge_skip=true",
                "training.save_best=false",
            ],
        )
    cfg.task.data_dir = str(directory)
    cfg.output_dir = str(output / name / str(horizon))
    trainer = Trainer.from_config(cfg)
    trainer.train(1)
    trainer.save_checkpoint()
    trainer.model.eval()
    with torch.inference_mode():
        bank = ForecastBank.fit(data.train)
        inputs = data.test.values[8640 - length :].unfold(0, length, 1).transpose(1, 2)
        observed = data.test.values[8640:]
        targets = observed.unfold(0, horizon, 1).transpose(1, 2)
        candidates = torch.empty(len(targets), horizon, values.size(1), len(EXPERTS) + 1)
        for start in range(0, len(targets), 128):
            end = min(start + 128, len(targets))
            x = inputs[start:end]
            candidates[start:end, ..., :-1] = bank.predict(x)
            candidates[start:end, ..., -1] = trainer.model({"inputs": x})["predictions"]
        # The ridge reference selects centering once, using validation origins only.
        val = len(data.val)
        errors = (candidates[:val, ..., :2] - targets[:val, ..., None]).square().mean((0, 1, 2))
        best = int(errors.argmin())
        linear = issue(candidates[..., :-1], observed)
        adaptive = issue(candidates, observed)
        result = {"selected_ridge": EXPERTS[best], "validation_mse": errors.tolist()}
        for period, start, stop in (("test", 11520, 14400), ("tail", 14400, len(values))):
            idx = slice(start - 8640, stop - 8640 - horizon + 1)
            point = {
                "ridge": candidates[idx, ..., best],
                "graft_ridge": candidates[idx, ..., -1],
                "adaptive_linear": linear.point[idx],
                "adaptive": adaptive.point[idx],
            }
            result[period] = compare(targets[idx], point, adaptive.radius[idx])
            result[period]["mean_weights"] = dict(
                zip(
                    (*EXPERTS, "graft_ridge"),
                    adaptive.weights[idx].mean((0, 1)).tolist(),
                    strict=True,
                )
            )
        return result


def run(directory: Path, output: Path, horizons: list[int]) -> None:
    if len(set(horizons)) != len(horizons) or any(h < 1 or h > 720 for h in horizons):
        raise ValueError("Distinct forecast horizons between 1 and 720 required")
    torch.set_num_threads(1)
    report = {
        "environment": environment("cpu"),
        "dataset_sha256": DIGESTS,
        "context": 336,
        "seed": 42,
        "history": 672,
        "update": 24,
        "shrink": 0.1,
        "nominal_coverage": 0.9,
        "results": {},
    }
    for name in DIGESTS:
        report["results"][name] = {}
        for horizon in horizons:
            row = evaluate(name, horizon, directory, output)
            report["results"][name][horizon] = row
            print(
                name, horizon, {k: v["mse"] for k, v in row["test"]["models"].items()}, flush=True
            )
            (output / "adaptive.json").write_text(
                json.dumps(report, allow_nan=False, indent=2) + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/adaptive"))
    parser.add_argument("--horizons", nargs="+", type=int, default=[24, 96, 192, 336, 720])
    args = parser.parse_args()
    run(args.data_dir, args.output, args.horizons)
