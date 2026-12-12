"""Predict new FordA or IMDB-BINARY examples from JSON Lines and a checkpoint alone."""

import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from graft_net.data.classification import collate_graphs, graph_features, sensor_features
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.graph_prediction import GraphPredictionModel
from graft_net.tasks.sequence_classification import SequenceClassificationModel


def graph(record: dict, limit: int) -> dict:
    n = record.get("nodes")
    edges = record.get("edges")
    if type(n) is not int or not 1 <= n <= limit or not isinstance(edges, list):
        raise ValueError(f"Expected 1 to {limit} nodes and an edges list")
    adj = torch.zeros(n, n)
    for edge in edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or any(type(v) is not int or not 0 <= v < n for v in edge)
            or edge[0] == edge[1]
        ):
            raise ValueError("Expected non-loop edges between zero-based node indices")
        i, j = edge
        adj[i, j] = adj[j, i] = 1
    return {"node_features": graph_features(adj), "adjacency": adj}


@torch.inference_mode()
def classify(checkpoint: Path, source: Path, output: Path) -> None:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = GraftNetConfig(**saved["model_config"])
    dataset = saved["experiment_config"]["task"]["dataset"]
    if dataset == "forda":
        model = SequenceClassificationModel(cfg=cfg)
        labels = [-1, 1]
    elif dataset == "imdb_binary":
        model = GraphPredictionModel(cfg=cfg)
        labels = [0, 1]
    else:
        raise ValueError("Expected a FordA or IMDB-BINARY checkpoint")
    model.load_state_dict(saved["model_state"])
    model.eval()
    predictions = []
    with source.open() as file:
        while lines := list(islice(file, 64)):
            records = [json.loads(line) for line in lines]
            if not all(isinstance(r, dict) for r in records):
                raise ValueError("Expected one JSON object per line")
            if dataset == "forda":
                batch = {
                    "inputs": sensor_features(
                        torch.tensor([r["samples"] for r in records], dtype=torch.float32)
                    )
                }
            else:
                batch = collate_graphs([graph(r, cfg.max_seq_len) for r in records])
            scores = model(batch)["logits"].softmax(-1)
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite prediction")
            for row in scores.tolist():
                predictions.append(
                    {
                        "label": labels[int(row[1] > row[0])],
                        "scores": dict(zip(labels, row, strict=True)),
                    }
                )
    if not predictions:
        raise ValueError("Input file is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as dest:
        for prediction in predictions:
            print(json.dumps(prediction, allow_nan=False), file=dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    classify(**vars(parser.parse_args()))
