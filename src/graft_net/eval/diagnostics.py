"""Inspect last-layer expert decisions against all candidates on validation data."""

import json
from pathlib import Path

import torch

from graft_net.models.backbone import GraftNetBackbone
from graft_net.models.block import BlockOutput
from graft_net.modules.experts import GradientRoutedExperts
from graft_net.train.trainer import Trainer
from graft_net.viz.gradient_utility import plot_gradient_utility
from graft_net.viz.routing_patterns import plot_routing_heatmap
from graft_net.viz.topology_graphs import plot_topology_graph


@torch.enable_grad()
def inspect_checkpoint(checkpoint: Path, output: Path) -> dict:
    """Collect all-expert targets without dropout, optimizer steps or sampled probes."""
    trainer = Trainer.from_checkpoint(checkpoint, output_dir=output / "config")
    cfg = trainer.cfg
    if cfg.model_name != "graft_net" or not cfg.use_gradient_routing:
        raise ValueError("Diagnostics require GRAFT with expert routing enabled")
    model = trainer.model.eval()
    # Only these two forward paths use the training flag to build utility targets.
    # Leave the attention layer, backbone and dropout modules in evaluation mode.
    cfg.utility_probes = None
    cfg.lambda_grad = 1
    model.training = True
    for module in model.modules():
        if isinstance(module, GradientRoutedExperts):
            module.training = True
    captured: list[BlockOutput] = []
    assert isinstance(model.backbone, GraftNetBackbone)
    handle = model.backbone.blocks[-1].register_forward_hook(
        lambda _module, _args, block: captured.append(block)
    )
    counts = torch.zeros(cfg.num_experts, dtype=torch.long)
    tokens = correct = eligible = hits = 0
    try:
        for i, batch in enumerate(trainer.val_loader):
            result = model(batch)
            block = captured.pop()
            scores = result["routing_scores"].detach()
            target = result["routing_targets"]
            selected = block.expert_out.selected_experts
            mask = batch.get("attention_mask", torch.ones(scores.shape[:2], dtype=torch.bool))
            counts += torch.bincount(selected[mask].flatten(), minlength=cfg.num_experts)
            tokens += int(mask.sum())
            best = target.amax(-1, keepdim=True)
            valid = mask & ((target == best).sum(-1) == 1)
            winner = target.argmax(-1)
            correct += int(((scores.argmax(-1) == winner) & valid).sum())
            hits += int(((selected == winner.unsqueeze(-1)).any(-1) & valid).sum())
            eligible += int(valid.sum())
            if i == 0:
                plot_routing_heatmap(
                    scores[:1, mask[0]],
                    output / "routing.png",
                    title="Validation sample 0 · router softmax",
                )
                if cfg.use_latent_topology:
                    adjacency = block.topo_out.hard_adjacency[:1, mask[0]][:, :, mask[0]]
                    plot_topology_graph(
                        adjacency,
                        output / "topology.png",
                        title="Validation sample 0 · message flow (sender to receiver)",
                    )
            if valid.any() and eligible == int(valid.sum()):
                plot_gradient_utility(
                    scores[valid],
                    target[valid],
                    output / "utility.png",
                    title=f"Validation batch {i} · all-expert comparison",
                )
    finally:
        handle.remove()
    load = counts.double() / counts.sum()
    report = {
        "epoch": trainer._epoch,
        "seed": cfg.seed,
        "dataset": trainer.experiment_config.task.dataset if trainer.experiment_config else None,
        "layer": cfg.num_layers - 1,
        "tokens": tokens,
        "unique_utility_maxima": eligible,
        "load": load.tolist(),
        "effective_experts": float(torch.special.entr(load).sum().exp()),
        "top1_agreement": correct / eligible if eligible else None,
        "random_top1": 1 / cfg.num_experts,
        "topk_recall": hits / eligible if eligible else None,
        "random_topk": cfg.experts_topk / cfg.num_experts,
    }
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
