"""Compare predeclared ETT models. Test scores never enter training or selection."""

import json
from pathlib import Path
from statistics import mean, stdev

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from graft_net.data.ett import CHANNELS, DIGESTS, load_ett
from graft_net.eval.forecast import references, score
from graft_net.experiments import run_experiment
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.time_series_forecasting import TimeSeriesForecastingModel

VARIANTS = {
    "transformer": {"model_name": "transformer"},
    "graft": {},
    "transformer_ridge": {"model_name": "transformer", "ridge_skip": True},
    "graft_ridge": {"ridge_skip": True},
    "no_utility": {"ridge_skip": True, "lambda_grad": 0.0},
    "full_utility": {"ridge_skip": True, "utility_probes": None},
}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for variant in dict.fromkeys(row["variant"] for row in rows):
        runs = [row for row in rows if row["variant"] == variant]
        stats = {"runs": len(runs)}
        for name in ("mse", "mae"):
            values = [row["test"][name] for row in runs]
            stats[name] = mean(values)
            stats[f"{name}_sd"] = stdev(values) if len(values) > 1 else None
        summary[variant] = stats
    return summary


def study(cfg: DictConfig) -> dict:
    datasets, seeds, variants = map(list, (cfg.study.datasets, cfg.study.seeds, cfg.study.variants))
    for items in (datasets, seeds, variants):
        if not items or len(items) != len(set(items)):
            raise ValueError("Study lists must be nonempty and unique")
    if not set(variants) <= VARIANTS.keys() or not set(datasets) <= DIGESTS.keys():
        raise ValueError("Unknown dataset or variant")
    if not cfg.training.save_best or not cfg.task.variate_tokens or cfg.model.ridge_skip:
        raise ValueError("Study requires save_best, variate tokens and base ridge_skip=false")
    if (
        cfg.model.model_name != "graft_net"
        or cfg.model.utility_probes is None
        or cfg.model.lambda_grad <= 0
    ):
        raise ValueError("Study requires a sampled utility GRAFT model")
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.compute.num_threads)
    task = cfg.task
    results = {}
    for dataset in datasets:
        splits = load_ett(Path(task.data_dir), dataset, task.context_len, task.horizon)
        rows = []
        for name, predict in references(splits.train).items():
            rows.append(
                {
                    "variant": name,
                    "seed": None,
                    "val_mse": score(predict, splits.val, cfg.compute.batch_size)["mse"],
                    "test": score(predict, splits.test, cfg.compute.batch_size),
                }
            )
        for variant in variants:
            for seed in seeds:
                directory = root / dataset / variant / str(seed)
                run = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
                run.seed = run.model.seed = seed
                run.task.dataset = dataset
                run.output_dir = str(directory)
                for key, value in VARIANTS[variant].items():
                    run.model[key] = value
                evidence = run_experiment(run, cfg.training.num_epochs, directory)
                best = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
                model = TimeSeriesForecastingModel(cfg=GraftNetConfig(**best["model_config"]))
                model.load_state_dict(best["model_state"])
                model.eval()

                def forecast(x, model=model):
                    return model({"inputs": x})["predictions"]

                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "parameters": evidence["parameters"],
                        "best_epoch": best["epoch"],
                        "val_mse": best["history"]["val/mse"][-1],
                        "test": score(forecast, splits.test, cfg.compute.batch_size),
                    }
                )
        results[dataset] = {
            "sha256": DIGESTS[dataset],
            "origins": [len(splits.train), len(splits.val), len(splits.test)],
            "runs": rows,
            "summary": summarize(rows),
        }
    report = {
        "environment": evidence["environment"],
        "channels": CHANNELS,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "results": results,
    }
    (root / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, result in results.items():
        print(name, json.dumps(result["summary"], indent=2))
    return report


@hydra.main(version_base="1.3", config_path="../configs", config_name="forecast_study")
def main(cfg: DictConfig) -> None:
    study(cfg)


if __name__ == "__main__":
    main()
