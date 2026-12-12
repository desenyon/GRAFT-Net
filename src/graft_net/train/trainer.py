"""Shared task trainer with explicit tracking, reproducible checkpoints, and AMP."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from graft_net.eval.evaluator import evaluate
from graft_net.losses.total import compute_total_loss
from graft_net.models.config import GraftNetConfig
from graft_net.train import parallel
from graft_net.utils.logging import get_logger

logger = get_logger(__name__)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: GraftNetConfig,
        output_dir: Path,
        *,
        device: str = "auto",
        experiment_config: DictConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_config = experiment_config
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda, mps, or auto")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.network, self.train_loader = parallel.prepare(
            self.model, train_loader, self.device, cfg.seed
        )
        self.val_loader = val_loader
        training = experiment_config.get("training", {}) if experiment_config else {}
        self.accumulation = training.get("accumulation_steps", 1)
        self.patience = training.get("patience")
        for setting in (self.accumulation, self.patience):
            if setting is not None and (type(setting) is not int or setting <= 0):
                raise ValueError("accumulation_steps and patience must be positive integers")
        if self.accumulation is None:
            raise ValueError("accumulation_steps must be positive")
        self.optimizer = AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        self.scheduler = LambdaLR(
            self.optimizer, lambda step: min(1.0, (step + 1) / max(1, cfg.warmup_steps))
        )
        self.use_amp = cfg.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self._step = 0
        self._epoch = 0
        self.history: dict[str, list[float]] = {}
        self._mlflow_run_id: str | None = None
        if not parallel.primary():
            return
        if experiment_config is not None:
            OmegaConf.save(experiment_config, self.output_dir / "config.yaml", resolve=True)
        (self.output_dir / "model_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    @classmethod
    def from_config(cls, config: DictConfig, output_dir: Path | None = None) -> Trainer:
        from graft_net.experiments import build_trainer

        return build_trainer(config, output_dir)

    @classmethod
    def for_smoke_test(
        cls,
        output_dir: Path | str = "/tmp/graft_smoke",  # noqa: S108 - legacy smoke API default
        task_name: str = "sequence_classification",
        num_classes: int = 4,
        seed: int = 42,
    ) -> Trainer:
        cfg = replace(
            GraftNetConfig().smoke_test_variant(),
            task_name=task_name,
            num_classes=num_classes,
            seed=seed,
            warmup_steps=0,
        )
        config = OmegaConf.create(
            {
                "model": asdict(cfg),
                "output_dir": str(output_dir),
                "compute": {"batch_size": 8, "num_workers": 0, "num_threads": 1, "device": "cpu"},
                "task": {
                    "name": task_name,
                    "dataset": "synthetic",
                    "num_train_samples": 24,
                    "num_val_samples": 8,
                    "num_classes": num_classes,
                    "seq_len": 8,
                    "context_len": 8,
                    "num_nodes": 8,
                    "horizon": 4,
                    "input_features": 3,
                    "embed_dim_nodes": cfg.embed_dim,
                    "edge_prob": 0.3,
                },
                "tracking": {"enabled": False},
            }
        )
        return cls.from_config(config)

    def run_smoke_epoch(self) -> dict[str, float]:
        return {**self._train_epoch(), **self.evaluate()}

    def train(self, num_epochs: int = 10) -> dict[str, list[float]]:
        """Train additional epochs; MLflow is opt-in and never silently required."""
        if num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        tracking = self.experiment_config.get("tracking", {}) if self.experiment_config else {}
        if tracking.get("enabled", False) and parallel.primary():
            try:
                import mlflow
            except ImportError as exc:
                raise RuntimeError("Install graft-net[tracking] to enable MLflow") from exc
            if tracking.get("uri"):
                mlflow.set_tracking_uri(tracking["uri"])
            mlflow.set_experiment(tracking.get("experiment", "graft-net"))
            with mlflow.start_run() as run:
                self._mlflow_run_id = run.info.run_id
                mlflow.log_params(asdict(self.cfg))
                self._run_epochs(num_epochs, tracker=mlflow)
        else:
            self._run_epochs(num_epochs)
        return self.history

    def _run_epochs(self, num_epochs: int, tracker: Any = None) -> None:
        for _ in range(num_epochs):
            metrics = {
                **self._train_epoch(),
                **parallel.reduce_metrics(self.evaluate(), self.device),
            }
            if not math.isfinite(metrics["val/task_loss"]):
                raise FloatingPointError(f"Non-finite validation loss at step {self._step}")
            self._epoch += 1
            for name, value in metrics.items():
                self.history.setdefault(name, []).append(value)
            training = self.experiment_config.get("training", {}) if self.experiment_config else {}
            validation = self.history["val/task_loss"]
            if training.get("save_best", False) and validation[-1] < min(
                validation[:-1], default=float("inf")
            ):
                self.save_checkpoint(self.output_dir / "best.pt")
            if tracker is not None:
                tracker.log_metrics(metrics, step=self._step)
            if parallel.primary():
                (self.output_dir / "history.json").write_text(json.dumps(self.history, indent=2))
                logger.info("Epoch %s: %s", self._epoch, metrics)
            if (
                self.patience
                and len(validation) - 1 - validation.index(min(validation)) >= self.patience
            ):
                break

    def _train_epoch(self) -> dict[str, float]:
        parallel.start_epoch(self.train_loader, self._epoch, self.cfg.seed)
        self.network.train()
        totals: dict[str, float] = {}
        count = 0
        start = time.perf_counter()
        pending = 0
        self.optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(self.train_loader, 1):
            batch = {key: value.to(self.device) for key, value in batch.items()}
            size = next(iter(batch.values())).shape[0]
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.network(batch)
                losses = compute_total_loss(
                    outputs,
                    lambda_future=self.cfg.lambda_future,
                    lambda_grad=self.cfg.lambda_grad,
                    lambda_topology=self.cfg.lambda_topology,
                    lambda_balance=self.cfg.lambda_balance,
                )
            loss = losses["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {self._step}")
            # Weight uneven microbatches by example count, including the final group.
            multiplier = size if self.accumulation > 1 else 1
            self.scaler.scale(loss * multiplier).backward()
            pending += multiplier
            if index % self.accumulation == 0:
                self._update(pending)
                pending = 0
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + value.detach().item() * size
            count += size
        if pending:
            self._update(pending)
        if count == 0:
            raise ValueError("Training loader is empty")
        metrics = {f"train/{name}_loss": value / count for name, value in totals.items()}
        metrics["train/throughput"] = (
            parallel.world_size() * count / max(time.perf_counter() - start, 1e-9)
        )
        metrics["train/learning_rate"] = self.optimizer.param_groups[0]["lr"]
        return parallel.reduce_metrics(metrics, self.device)

    def _update(self, denominator: int) -> None:
        if denominator > 1:
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(denominator)
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=not self.use_amp
        )
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() >= before:
            self.scheduler.step()
            self._step += 1
        self.optimizer.zero_grad(set_to_none=True)

    def evaluate(self, split: str = "val") -> dict[str, float]:
        loader = self.val_loader
        if split == "test":
            from graft_net.data.classification import REAL_TASKS, classification_data
            from graft_net.data.ett import DIGESTS, load_ett

            if self.experiment_config is None:
                raise ValueError("Test evaluation requires real data")
            task = self.experiment_config.task
            if task.dataset in DIGESTS:
                test_data: torch.utils.data.Dataset = load_ett(
                    Path(task.data_dir), task.dataset, task.context_len, task.horizon
                ).test
            elif task.dataset == "csv":
                from graft_net.data.series import csv_splits

                test_data = csv_splits(task).test
            elif task.dataset in REAL_TASKS:
                test_data = classification_data(Path(task.data_dir), task.dataset, "test")
            else:
                raise ValueError("Test evaluation requires real data")
            loader = DataLoader(
                test_data,
                batch_size=self.val_loader.batch_size,
                collate_fn=self.val_loader.collate_fn,
            )
        elif split != "val":
            raise ValueError("Choose evaluation_split=val or test")
        return {
            key.replace("eval/", f"{split}/", 1): value
            for key, value in evaluate(self.model, loader, self.device).items()
        }

    def _eval_epoch(self) -> dict[str, float]:
        """Compatibility alias; new callers should use evaluate()."""
        return self.evaluate()

    def save_checkpoint(self, path: Path | None = None) -> Path:
        path = Path(path) if path else self.output_dir / f"checkpoint_step{self._step}.pt"
        if not parallel.primary():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        config = (
            OmegaConf.to_container(self.experiment_config, resolve=True)
            if self.experiment_config
            else None
        )
        payload = {
            "format_version": 2,
            "world_size": parallel.world_size(),
            "model_state": self.model.state_dict(),
            "model_config": asdict(self.cfg),
            "experiment_config": config,
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "step": self._step,
            "epoch": self._epoch,
            "history": self.history,
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "loader_rng_state": self.train_loader.generator.get_state()
            if self.train_loader.generator
            else None,
            "mps_rng_state": torch.mps.get_rng_state() if self.device.type == "mps" else None,
            "cuda_rng_state": torch.cuda.get_rng_state_all()
            if self.device.type == "cuda"
            else None,
        }
        normalization = getattr(self.train_loader.dataset, "normalization", None)
        if normalization is not None:
            payload["normalization"] = normalization
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        return path

    def load_checkpoint(self, path: Path, *, restore_rng: bool = True) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if "model_config" in ckpt and GraftNetConfig(**ckpt["model_config"]) != self.cfg:
            raise ValueError("Checkpoint model config differs; use Trainer.from_checkpoint()")
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
            self.scaler.load_state_dict(ckpt["scaler_state"])
        self._step, self._epoch = ckpt.get("step", 0), ckpt.get("epoch", 0)
        self.history = ckpt.get("history", {})
        if restore_rng and "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
            random.setstate(ckpt["python_rng_state"])
            if self.train_loader.generator is not None and ckpt.get("loader_rng_state") is not None:
                self.train_loader.generator.set_state(ckpt["loader_rng_state"])
            if self.device.type == "mps" and ckpt.get("mps_rng_state") is not None:
                torch.mps.set_rng_state(ckpt["mps_rng_state"])
            if self.device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])

    @classmethod
    def from_checkpoint(
        cls, path: Path, *, output_dir: Path | None = None, device: str = "cpu"
    ) -> Trainer:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if not ckpt.get("experiment_config"):
            raise ValueError(
                "Checkpoint lacks experiment config; construct a matching Trainer "
                "and call load_checkpoint"
            )
        config = OmegaConf.create(ckpt["experiment_config"])
        config.compute.device = device
        config.output_dir = str(output_dir or Path(path).parent / "evaluation")
        trainer = cls.from_config(config)
        trainer.load_checkpoint(path)
        return trainer
