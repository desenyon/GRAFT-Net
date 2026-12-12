"""Compare selected checkpoints on the same real classification splits."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from hydra import compose, initialize_config_dir

from graft_net.data.classification import FILES
from graft_net.experiments import run_experiment
from graft_net.train.trainer import Trainer


def run(root: Path, directory: Path, seeds: list[int], epochs: int) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Pass distinct seeds")
    results = {}
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
    ):
        for task, control in [("forda", "transformer"), ("imdb_binary", "graph_transformer")]:
            results[task] = {}
            for name in (control, "graft_net"):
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
                            f"model.model_name={name}",
                            f"training.num_epochs={epochs}",
                        ],
                    )
                    config.output_dir = str(output)
                    config.task.data_dir = str(directory)
                    evidence = run_experiment(config, epochs, output)
                    trainer = Trainer.from_checkpoint(output / "best.pt")
                    rows.append(
                        {
                            "seed": seed,
                            "validation_epoch": evidence["best_epoch"],
                            "validation_loss": min(evidence["history"]["val/task_loss"]),
                            "parameters": evidence["parameters"],
                            **trainer.evaluate("test"),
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
    (root / "classification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/classification"))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    run(args.output, args.data_dir, args.seeds, args.epochs)
