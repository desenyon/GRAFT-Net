"""Shared, deterministic construction for CLIs, sweeps, and small smoke tests."""

from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, random_split

from graft_net.data.classification import REAL_TASKS, classification_data, collate_graphs
from graft_net.data.ett import CHANNELS, DIGESTS, ForecastSplits, ForecastWindows, load_ett
from graft_net.data.graph_synthetic import SyntheticGraphDataset
from graft_net.data.relational import AssociativeRecall, EdgeMatch
from graft_net.data.sequence_synthetic import SyntheticSequenceDataset
from graft_net.data.series import csv_splits
from graft_net.data.time_series_synthetic import SyntheticTimeSeriesDataset
from graft_net.models.baselines.ridge import fit_ridge
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.graph_prediction import GraphPredictionModel
from graft_net.tasks.sequence_classification import SequenceClassificationModel
from graft_net.tasks.time_series_forecasting import TimeSeriesForecastingModel
from graft_net.train.parallel import primary, world_size
from graft_net.utils.seeding import set_seed

if TYPE_CHECKING:
    from graft_net.train.trainer import Trainer

TASK_NAMES = ("sequence_classification", "time_series_forecasting", "graph_prediction")


def resolve_model_config(config: DictConfig) -> GraftNetConfig:
    if config.task.dataset == "csv" and config.task.columns is None:
        csv_splits(config.task)
    values = OmegaConf.to_container(config.model, resolve=True)
    if not isinstance(values, dict):
        raise ValueError("model must be a mapping")
    allowed = {field.name for field in fields(GraftNetConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    model_values: dict[str, Any] = {str(key): value for key, value in values.items()}
    model_values.update(
        task_name=config.task.name,
        num_classes=config.task.get("num_classes", 10),
        forecast_horizon=config.task.get("horizon", 12),
        input_features=len(config.task.columns)
        if config.task.dataset == "csv"
        else config.task.get("input_features", 7),
        node_input_dim=config.task.get("embed_dim_nodes"),
        observed_graph=config.task.get("observed_graph", config.task.dataset == "edge_match"),
        query_readout=config.task.dataset == "recall",
        spectral_input=config.task.dataset == "forda",
    )
    if config.task.get("variate_tokens", False):
        model_values["variate_context"] = int(config.task.context_len)
    return GraftNetConfig(**model_values)


def build_loaders(
    config: DictConfig, cfg: GraftNetConfig, csv_data: ForecastSplits | None = None
) -> tuple[DataLoader, DataLoader]:
    task = config.task
    if int(config.compute.batch_size) <= 0:
        raise ValueError("Dataset sizes and batch_size must be positive")
    if int(config.compute.num_workers) < 0:
        raise ValueError("num_workers must be nonnegative")
    length_fields = {
        "sequence_classification": "seq_len",
        "time_series_forecasting": "context_len",
        "graph_prediction": "num_nodes",
    }
    if cfg.task_name not in length_fields:
        raise ValueError(f"Unknown task {cfg.task_name!r}; choose from {TASK_NAMES}")
    length = int(task[length_fields[cfg.task_name]])
    tokens = cfg.input_features if cfg.variate_context is not None else length
    if not 0 < tokens <= cfg.max_seq_len:
        raise ValueError(
            f"Task token count {tokens} must be positive and <= max_seq_len={cfg.max_seq_len}"
        )
    if task.dataset in DIGESTS:
        if cfg.task_name != "time_series_forecasting" or cfg.input_features != len(CHANNELS):
            raise ValueError("Hourly ETT requires forecasting with seven features")
        splits = load_ett(Path(task.data_dir), task.dataset, length, cfg.forecast_horizon)
        train: Dataset = splits.train
        val: Dataset = splits.val
    elif task.dataset == "csv":
        data = csv_data or csv_splits(task)
        train, val = data.train, data.val
    elif task.dataset in REAL_TASKS:
        if cfg.task_name != REAL_TASKS[task.dataset] or cfg.num_classes != 2:
            raise ValueError("Expected matching binary classification task")
        if task.dataset == "imdb_binary" and (cfg.node_input_dim != 4 or length != 136):
            raise ValueError("IMDB-BINARY requires 4 features and capacity for 136 nodes")
        if task.dataset == "forda" and length != 17:
            raise ValueError("FordA produces 17 windows")
        train = classification_data(Path(task.data_dir), task.dataset, "train")
        val = classification_data(Path(task.data_dir), task.dataset, "val")
    elif task.dataset in ("synthetic", "edge_match", "recall"):
        train, val = _synthetic_splits(task, cfg, length)
    else:
        raise ValueError(
            f"Choose synthetic, edge_match, recall, csv or one of {(*DIGESTS, *REAL_TASKS)}"
        )
    loader_args: dict[str, Any] = {
        "batch_size": int(config.compute.batch_size),
        "collate_fn": collate_graphs if task.dataset == "imdb_binary" else None,
        "num_workers": int(config.compute.num_workers),
    }
    return (
        DataLoader(
            train,
            shuffle=True,
            generator=torch.Generator().manual_seed(cfg.seed + 2),
            **loader_args,
        ),
        DataLoader(val, generator=torch.Generator().manual_seed(cfg.seed + 3), **loader_args),
    )


def _synthetic_splits(
    task: DictConfig, cfg: GraftNetConfig, length: int
) -> tuple[Dataset, Dataset]:
    n_train, n_val = int(task.num_train_samples), int(task.num_val_samples)
    if min(n_train, n_val) <= 0:
        raise ValueError("Dataset sizes must be positive")
    common: dict[str, Any] = {"num_samples": n_train + n_val, "seed": cfg.seed}
    dataset: Dataset
    if task.dataset == "edge_match":
        if cfg.task_name != "graph_prediction" or cfg.node_input_dim != 2 or cfg.num_classes != 2:
            raise ValueError("Edge match needs graph prediction with two features and two classes")
        dataset = EdgeMatch(**common, num_nodes=length)
    elif task.dataset == "recall":
        if cfg.task_name != "sequence_classification":
            raise ValueError("Recall needs sequence classification")
        dataset = AssociativeRecall(
            **common, seq_len=length, embed_dim=cfg.embed_dim, num_classes=cfg.num_classes
        )
    elif cfg.task_name == "sequence_classification":
        dataset = SyntheticSequenceDataset(
            **common, seq_len=length, embed_dim=cfg.embed_dim, num_classes=cfg.num_classes
        )
    elif cfg.task_name == "time_series_forecasting":
        dataset = SyntheticTimeSeriesDataset(
            **common,
            context_len=length,
            horizon=cfg.forecast_horizon,
            input_features=cfg.input_features,
        )
    else:
        if not 0 <= float(task.edge_prob) <= 1:
            raise ValueError("edge_prob must be in [0, 1]")
        dataset = SyntheticGraphDataset(
            **common,
            num_nodes=length,
            embed_dim=cfg.node_input_dim or cfg.embed_dim,
            num_classes=cfg.num_classes,
            edge_prob=float(task.edge_prob),
        )
    # One generated population shares class offsets; separate datasets with different
    # seeds would accidentally change the label-to-pattern mapping between splits.
    train, val = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(cfg.seed + 1)
    )
    return train, val


def build_trainer(config: DictConfig, output_dir: Path | None = None) -> "Trainer":
    from graft_net.train.trainer import Trainer

    data = csv_splits(config.task) if config.task.dataset == "csv" else None
    cfg = resolve_model_config(config)
    threads = int(config.compute.get("num_threads", 1))
    if threads <= 0:
        raise ValueError("num_threads must be positive")
    torch.set_num_threads(threads)
    set_seed(cfg.seed)
    train, val = build_loaders(config, cfg, data)
    model_type = {
        "sequence_classification": SequenceClassificationModel,
        "time_series_forecasting": TimeSeriesForecastingModel,
        "graph_prediction": GraphPredictionModel,
    }[cfg.task_name]
    model = model_type(cfg=cfg)
    if cfg.ridge_skip:
        if not isinstance(train.dataset, ForecastWindows):
            raise ValueError("ridge_skip requires chronological forecasting windows")
        model.ridge_weights.copy_(fit_ridge(train.dataset, centered=True))
    return Trainer(
        model,
        train,
        val,
        cfg,
        output_dir or Path(config.output_dir),
        device=str(config.compute.get("device", "cpu")),
        experiment_config=config,
    )


def run_experiment(config: DictConfig, num_epochs: int, output_dir: Path) -> dict[str, Any]:
    """Train one actual model and persist reviewable run evidence."""
    import json

    trainer = build_trainer(config, output_dir)
    history = trainer.train(num_epochs)
    checkpoint = trainer.save_checkpoint()
    result = {
        "model": trainer.cfg.model_name,
        "task": trainer.cfg.task_name,
        "backbone": type(trainer.model.backbone).__name__,
        "seed": trainer.cfg.seed,
        "epochs": len(history["val/task_loss"]),
        "world_size": world_size(),
        "best_epoch": history["val/task_loss"].index(min(history["val/task_loss"])) + 1,
        "best_checkpoint": str((output_dir / "best.pt").resolve())
        if config.get("training", {}).get("save_best", False)
        else None,
        "parameters": sum(p.numel() for p in trainer.model.parameters()),
        "metrics": {key: values[-1] for key, values in history.items()},
        "checkpoint": str(checkpoint.resolve()),
        "history": history,
        "environment": environment(str(trainer.device)),
    }
    if primary():
        (output_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def environment(device: str) -> dict[str, Any]:
    """Capture the source and runtime of a training or evaluation run."""
    import platform
    import shutil
    import subprocess

    git = shutil.which("git")
    source_root = Path(__file__).resolve().parents[2]
    revision = (
        subprocess.run(  # noqa: S603 - resolved executable and fixed arguments
            [git, "rev-parse", "HEAD"], cwd=source_root, capture_output=True, text=True, check=False
        )
        if git
        else None
    )
    dirty = (
        subprocess.run(  # noqa: S603 - resolved executable and fixed arguments
            [git, "status", "--porcelain"],
            cwd=source_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if git
        else None
    )
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": device,
        "git_commit": revision.stdout.strip()
        if revision is not None and revision.returncode == 0
        else None,
        "git_dirty": bool(dirty.stdout.strip())
        if dirty is not None and dirty.returncode == 0
        else None,
    }
