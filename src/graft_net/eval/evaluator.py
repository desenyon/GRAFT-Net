"""Sample-weighted task metrics for all registered models."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device | None = None
) -> dict[str, float]:
    device = device or next(model.parameters(), torch.empty(0)).device
    was_training = model.training
    model.to(device).eval()
    total_loss = 0.0
    count = 0
    correct = 0
    absolute_error = 0.0
    elements = 0
    confusion = None
    try:
        with torch.inference_mode():
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                outputs = model(batch)
                size = next(iter(batch.values())).shape[0]
                total_loss += outputs["task_loss"].item() * size
                count += size
                if "logits" in outputs:
                    classes = outputs["logits"].size(-1)
                    predicted = outputs["logits"].argmax(-1)
                    correct += (predicted == batch["labels"]).sum().item()
                    encoded = (batch["labels"] * classes + predicted).cpu()
                    counts = torch.bincount(encoded, minlength=classes**2).view(classes, classes)
                    confusion = counts if confusion is None else confusion + counts
                if "predictions" in outputs:
                    absolute_error += (outputs["predictions"] - batch["targets"]).abs().sum().item()
                    elements += batch["targets"].numel()
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("Evaluation loader is empty")
    metrics = {"eval/task_loss": total_loss / count}
    if confusion is not None:
        actual = confusion.sum(1)
        observed = actual > 0
        hits = confusion.diag().double()
        metrics["eval/balanced_accuracy"] = (hits[observed] / actual[observed]).mean().item()
        denom = actual + confusion.sum(0)
        metrics["eval/macro_f1"] = (2 * hits[denom > 0] / denom[denom > 0]).mean().item()
        metrics["eval/accuracy"] = correct / count
    if elements:
        metrics["eval/mse"] = total_loss / count
        metrics["eval/mae"] = absolute_error / elements
    return metrics
