"""Process-group support for torchrun on CPU/Gloo or CUDA/NCCL."""

import os
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler


@contextmanager
def process_group(device: str) -> Iterator[None]:
    if device not in {"cpu", "cuda"}:
        raise ValueError("Distributed training requires compute.device=cpu or cuda")
    if device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        yield
    finally:
        dist.destroy_process_group()


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def primary() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def prepare(
    model: nn.Module, loader: DataLoader, device: torch.device, seed: int
) -> tuple[nn.Module, DataLoader]:
    if world_size() == 1:
        return model, loader
    ids = [torch.cuda.current_device()] if device.type == "cuda" else None
    # The set of active FFNs can differ between workers and between steps.
    network = DistributedDataParallel(model, device_ids=ids, find_unused_parameters=True)
    sampler: DistributedSampler = DistributedSampler(loader.dataset, shuffle=True, seed=seed + 2)
    sharded = DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        sampler=sampler,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        generator=loader.generator,
        pin_memory=device.type == "cuda",
    )
    return network, sharded


def start_epoch(loader: DataLoader, epoch: int, seed: int) -> None:
    if world_size() > 1:
        sampler = loader.sampler
        assert isinstance(sampler, DistributedSampler)
        sampler.set_epoch(epoch)
        # The epoch defines the dropout and sampling streams for a resumed job.
        torch.manual_seed(seed + (epoch + 1) * world_size() + dist.get_rank())


def reduce_metrics(metrics: dict[str, float], device: torch.device) -> dict[str, float]:
    if world_size() == 1:
        return metrics
    values = torch.tensor(list(metrics.values()), device=device, dtype=torch.float64)
    dist.all_reduce(values)
    return dict(zip(metrics, (values / world_size()).tolist(), strict=True))
