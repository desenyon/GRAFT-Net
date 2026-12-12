"""Measure peak process RSS and latency in a fresh process for each tile size."""

import argparse
import json
import resource
import statistics
import sys
import time

import torch

from graft_net.experiments import environment
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.sequence_classification import SequenceClassificationModel


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = GraftNetConfig(
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        max_seq_len=args.tokens,
        expert_hidden_dim=128,
        predictor_hidden_dim=64,
        topology_edge_hidden=32,
        topology_topk=2,
        gated_attention=True,
        topology_scorer="bilinear",
        inference_chunk_size=args.chunk,
    )
    model = SequenceClassificationModel(cfg=cfg).to(args.device).eval()
    batch = {"inputs": torch.randn(1, args.tokens, 64).to(args.device)}
    logits = model(batch)["logits"].cpu()
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        current = model(batch)["logits"].cpu()
        times.append((time.perf_counter() - start) * 1000)
        torch.testing.assert_close(current, logits)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "environment": environment(args.device),
                "tokens": args.tokens,
                "chunk": args.chunk,
                "milliseconds": times,
                "median_ms": statistics.median(times),
                "process_peak_mib": rss / (1024**2 if sys.platform == "darwin" else 1024),
                "logits": logits[0].tolist(),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
