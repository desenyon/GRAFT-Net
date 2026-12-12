"""Recomputation, optimizer update boundaries and real multi-process replay."""

from dataclasses import replace

import pytest
import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from graft_net.losses.total import compute_total_loss
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.sequence_classification import SequenceClassificationModel
from graft_net.train.trainer import Trainer
from tests.integration.test_experiment_factory import compose_test_config


def test_recomputed_blocks_match_all_gradients():
    cfg = replace(GraftNetConfig().smoke_test_variant(), utility_probes=1)
    batch = {"inputs": torch.randn(3, 6, 32), "labels": torch.tensor([0, 1, 0])}
    gradients = []
    for enabled in (False, True):
        torch.manual_seed(42)
        model = SequenceClassificationModel(cfg=replace(cfg, activation_checkpointing=enabled))
        compute_total_loss(model(batch))["total"].backward()
        gradients.append({k: p.grad for k, p in model.named_parameters()})
    torch.testing.assert_close(*gradients, atol=0, rtol=0)


class Regression(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, batch):
        y = batch["value"]
        loss = (self.weight - y).square().mean()
        zero = loss.new_zeros(())
        return {
            "task_loss": loss,
            "future_loss": zero,
            "grad_routing_loss": zero,
            "topology_loss": zero,
            "balance_loss": zero,
        }


def test_accumulation_weights_partial_batches_and_flushes(tmp_path):
    results = []
    for batch_size, steps in [(2, 3), (6, 1)]:
        data = [{"value": torch.tensor(float(i % 3))} for i in range(11)]
        loader = DataLoader(data, batch_size=batch_size)
        trainer = Trainer(
            Regression(),
            loader,
            loader,
            GraftNetConfig(max_grad_norm=100),
            tmp_path,
            experiment_config=compose_test_config(
                tmp_path, [f"training.accumulation_steps={steps}"]
            ),
        )
        trainer._train_epoch()
        assert trainer._step == 2
        results.append(trainer.optimizer.state_dict())
    torch.testing.assert_close(*results)
    trainer.accumulation = 4
    trainer._train_epoch()
    assert trainer._step == 3


def test_patience_and_invalid_settings(tmp_path, monkeypatch):
    cfg = compose_test_config(tmp_path, ["training.patience=2"])
    trainer = Trainer.from_config(cfg)
    monkeypatch.setattr(trainer, "evaluate", lambda: {"val/task_loss": 1.0})
    trainer.train(5)
    assert trainer._epoch == 3
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 1
    cfg.training.accumulation_steps = 0
    with pytest.raises(ValueError, match="positive"):
        Trainer.from_config(cfg)


def _worker(rank, folder):
    dist.init_process_group(
        "gloo", init_method=(folder / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        cfg = compose_test_config(
            folder,
            [
                "model=efficient",
                "task=recall",
                "model.activation_checkpointing=true",
                "training.accumulation_steps=2",
            ],
        )
        trainer = Trainer.from_config(cfg)
        trainer.train(1)
        checkpoint = trainer.save_checkpoint()
        dist.barrier()
        trainer.train(1)
        restored = Trainer.from_checkpoint(checkpoint, output_dir=folder / "resume")
        restored.train(1)
        assert restored.history["val/task_loss"] == trainer.history["val/task_loss"]
        for k, p in trainer.model.state_dict().items():
            torch.testing.assert_close(p, restored.model.state_dict()[k], rtol=0, atol=0)
            expected = p.clone()
            dist.broadcast(expected, src=0)
            torch.testing.assert_close(p, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.timeout(120)
def test_two_workers_resume_in_sync(tmp_path, monkeypatch):
    import sys

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("scorer", ["bilinear", "mlp"])
@pytest.mark.parametrize("observed", [True, False])
def test_chunked_inference_matches_dense_diagnostics(scorer, observed):
    from graft_net.models.backbone import GraftNetBackbone

    torch.manual_seed(42)
    cfg = replace(
        GraftNetConfig().smoke_test_variant(),
        topology_scorer=scorer,
        observed_graph=observed,
        gated_attention=True,
    )
    model = GraftNetBackbone(cfg).eval()
    x = torch.randn(3, 11, 32)
    mask = torch.arange(11)[None, :] < torch.tensor([1, 7, 11])[:, None]
    adj = torch.rand(3, 11, 11) > 0.5 if observed else None
    with torch.inference_mode():
        reference = model(x, mask, adj)
        cfg.inference_chunk_size = 3
        tiled = model(x, mask, adj)
    torch.testing.assert_close(tiled.hidden, reference.hidden)
    for a, b in zip(tiled.all_block_outputs, reference.all_block_outputs, strict=True):
        assert a.topo_out.soft_adjacency.numel() == 0
        torch.testing.assert_close(a.topo_out.mean_degree, b.topo_out.mean_degree)
        torch.testing.assert_close(a.topo_out.graph_entropy, b.topo_out.graph_entropy)
    assert model(x, mask, adj).all_block_outputs[0].topo_out.soft_adjacency.numel() > 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple GPU")
@pytest.mark.parametrize("recompute", ["true", "false"])
def test_mps_recomputes_sampled_experts_and_resumes(tmp_path, recompute):
    cfg = compose_test_config(
        tmp_path,
        [
            "model=efficient",
            "task=recall",
            "compute.device=mps",
            f"model.activation_checkpointing={recompute}",
        ],
    )
    trainer = Trainer.from_config(cfg)
    trainer.train(1)
    checkpoint = trainer.save_checkpoint()
    trainer.train(1)
    restored = Trainer.from_checkpoint(checkpoint, device="mps")
    restored.train(1)
    torch.testing.assert_close(
        trainer.model.state_dict(), restored.model.state_dict(), atol=0, rtol=0
    )
    assert restored._step == 6
    assert all(torch.isfinite(p).all() for p in restored.model.parameters())


def test_checkpoint_diagnostics_exclude_zero_gradient_tokens(tmp_path):
    from graft_net.eval.diagnostics import inspect_checkpoint

    cfg = compose_test_config(tmp_path, ["model=efficient", "task=recall"])
    trainer = Trainer.from_config(cfg)
    trainer.train(1)
    out = tmp_path / "inspected"
    report = inspect_checkpoint(trainer.save_checkpoint(), out)
    assert report["tokens"] == 8 * 9
    assert report["unique_utility_maxima"] == 8
    assert sum(report["load"]) == pytest.approx(1.0)
    assert 0 <= report["top1_agreement"] <= report["topk_recall"] <= 1
    for name in ("utility.png", "topology.png", "routing.png", "diagnostics.json"):
        assert (out / name).stat().st_size > 100
