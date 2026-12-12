"""Compare selected checkpoints on the same real classification splits."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from hydra import compose, initialize_config_dir

from graft_net.data.classification import FILES
from graft_net.eval.diagnostics import inspect_checkpoint
from graft_net.experiments import run_experiment
from graft_net.train.trainer import Trainer

ABLATIONS = {
    "efficient": [],
    "no_predictor": ["model.use_predictive_attention=false"],
    "no_topology": ["model.use_latent_topology=false"],
    "dense_ffn": ["model.use_gradient_routing=false"],
    "no_utility": ["model.lambda_grad=0"],
    "full_utility": ["model.utility_probes=null"],
}


def run(root: Path, directory: Path, seeds: list[int], epochs: int, ablate: bool = False) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Pass distinct seeds")
    results = {}
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
    ):
        for task, control in [("forda", "transformer"), ("imdb_binary", "graph_transformer")]:
            results[task] = {}
            variants = (
                ABLATIONS if ablate else {control: [f"model.model_name={control}"], "graft_net": []}
            )
            for name, overrides in variants.items():
                rows = []
                for seed in seeds:
                    output = root / task / name / str(seed)
                    config = compose(
                        "config",
                        overrides=[
                            "model=efficient",
                            "compute=classify",
                            f"task={task}",
                            f"seed={seed}",
                            *overrides,
                            f"training.num_epochs={epochs}",
                        ],
                    )
                    config.output_dir = str(output)
                    config.task.data_dir = str(directory)
                    evidence = run_experiment(config, epochs, output)
                    trainer = Trainer.from_checkpoint(output / "best.pt")
                    diagnostics = {}
                    if ablate and trainer.cfg.use_gradient_routing:
                        diagnostics["routing"] = inspect_checkpoint(
                            output / "best.pt", output / "diagnostics"
                        )
                    rows.append(
                        {
                            "seed": seed,
                            "validation_epoch": evidence["best_epoch"],
                            "validation_loss": min(evidence["history"]["val/task_loss"]),
                            "parameters": evidence["parameters"],
                            **trainer.evaluate("test"),
                            **diagnostics,
                        }
                    )
                scores = [row["test/accuracy"] for row in rows]
                results[task][name] = {
                    "runs": rows,
                    "mean_accuracy": mean(scores),
                    "sd_accuracy": stdev(scores) if len(scores) > 1 else None,
                }
    report = {
        "environment": evidence["environment"],
        "epochs": epochs,
        "files": FILES,
        "results": results,
    }
    filename = "ablations.json" if ablate else "classification.json"
    (root / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/classification"))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    run(args.output, args.data_dir, args.seeds, args.epochs, args.ablate)
