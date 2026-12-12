"""Time-Series Forecasting task model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from graft_net.models.baselines.ridge import ridge_forecast
from graft_net.models.config import GraftNetConfig
from graft_net.models.heads import ForecastingHead
from graft_net.models.registry import build_backbone
from graft_net.tasks.auxiliary import auxiliary_outputs


class TimeSeriesForecastingModel(nn.Module):
    """GRAFT-Net backbone + forecasting head.

    Input: (B, T, F) — batch of multivariate time series.
    Output: (B, horizon, F) — forecast.
    """

    ridge_weights: Tensor

    def __init__(
        self,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        horizon: int = 12,
        input_features: int = 7,
        cfg: GraftNetConfig | None = None,
    ) -> None:
        super().__init__()
        if cfg is None:
            from dataclasses import replace

            cfg = GraftNetConfig()
            cfg = replace(
                cfg,
                embed_dim=embed_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                forecast_horizon=horizon,
                input_features=input_features,
            )
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.variate_context or cfg.input_features, cfg.embed_dim)
        self.backbone = build_backbone(cfg)
        self.head: nn.Module
        if cfg.variate_context is None:
            self.head = ForecastingHead(cfg.embed_dim, cfg.input_features, cfg.forecast_horizon)
        else:
            self.head = nn.Linear(cfg.embed_dim, cfg.forecast_horizon)
            if cfg.ridge_skip:
                self.register_buffer(
                    "ridge_weights", torch.zeros(cfg.variate_context, cfg.forecast_horizon)
                )
                nn.init.zeros_(self.head.weight)
                nn.init.zeros_(self.head.bias)

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Omit targets for prediction. All normalization uses observed context only."""
        x = batch["inputs"]
        if x.ndim != 3 or x.shape[-1] != self.cfg.input_features:
            raise ValueError("Expected (batch, context, input_features)")
        if self.cfg.variate_context is None:
            backbone_out = self.backbone(self.input_proj(x))
            predictions = self.head(backbone_out.hidden)
        else:
            if x.shape[1] != self.cfg.variate_context:
                raise ValueError(f"Expected context length {self.cfg.variate_context}")
            variance, mean = torch.var_mean(x, dim=1, keepdim=True, correction=0)
            scale = (variance + 1e-5).sqrt()
            histories = ((x - mean) / scale).transpose(1, 2)
            backbone_out = self.backbone(self.input_proj(histories))
            baseline = (
                ridge_forecast(x, self.ridge_weights, centered=True)
                if self.cfg.ridge_skip
                else mean
            )
            predictions = self.head(backbone_out.hidden).transpose(1, 2) * scale + baseline
        if "targets" not in batch:
            return {"predictions": predictions}
        targets = batch["targets"]
        if targets.shape != predictions.shape:
            raise ValueError("Forecast targets must match prediction shape")
        task_loss = F.mse_loss(predictions, targets)

        return {
            "predictions": predictions,
            "task_loss": task_loss,
            **auxiliary_outputs(backbone_out, task_loss, self.cfg, self.training),
        }
