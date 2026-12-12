"""Offline real-task adapter and padding regressions."""

import hashlib
from dataclasses import replace
from zipfile import ZipFile

import pytest
import torch

from graft_net.data.classification import FILES, SocialGraphs, classification_data, collate_graphs
from graft_net.models.config import GraftNetConfig
from graft_net.tasks.graph_prediction import GraphPredictionModel
from graft_net.train.trainer import Trainer
from tests.integration.test_experiment_factory import compose_test_config


def _pin(monkeypatch, path):
    monkeypatch.setitem(FILES, path.name, ("", hashlib.sha256(path.read_bytes()).hexdigest()))


def test_sensor_test_is_independent_and_checkpoint_predicts(tmp_path, monkeypatch):
    for part in ("TRAIN", "TEST"):
        path = tmp_path / f"FordA_{part}.tsv"
        path.write_text(
            "".join(
                str(i % 2 * 2 - 1) + "\t" + "\t".join(str((j + i) % 7) for j in range(500)) + "\n"
                for i in range(30)
            )
        )
        _pin(monkeypatch, path)
    train, val = (classification_data(tmp_path, "forda", part) for part in ("train", "val"))
    assert not set(train.indices) & set(val.indices)
    assert train[0]["inputs"].shape == (17, 51)
    config = compose_test_config(
        tmp_path, ["task=forda", f"task.data_dir={tmp_path}", "model.max_seq_len=17"]
    )
    trainer = Trainer.from_config(config)
    trainer.train(1)
    restored = Trainer.from_checkpoint(tmp_path / "best.pt")
    assert 0 <= restored.evaluate("test")["test/macro_f1"] <= 1
    sample = restored.val_loader.dataset[0]
    assert restored.model({"inputs": sample["inputs"][None]})["logits"].shape == (1, 2)


def test_graph_partition_keeps_degree_groups_intact(tmp_path, monkeypatch):
    path = tmp_path / "graphs.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "dataset/IMDBBINARY/IMDBBINARY.txt",
            "40\n" + "".join(f"{n} {y}\n" + "0 0\n" * n for n in range(3, 23) for y in range(2)),
        )
    _pin(monkeypatch, path)
    graphs = SocialGraphs(path)
    groups = [{len(graphs[i]["adjacency"]) for i in part} for part in graphs.parts.values()]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 20
    config = compose_test_config(
        tmp_path,
        [
            "task=imdb_binary",
            f"task.data_dir={tmp_path}",
            "model.max_seq_len=136",
            "model=efficient",
        ],
    )
    trainer = Trainer.from_config(config)
    trainer.train(1)
    assert 0 <= trainer.evaluate("test")["test/balanced_accuracy"] <= 1


@pytest.mark.parametrize(
    "name", ["graft_net", "graph_transformer", "transformer", "moe_transformer"]
)
def test_padding_does_not_change_graph_logits(name):
    cfg = replace(
        GraftNetConfig().smoke_test_variant(),
        model_name=name,
        node_input_dim=4,
        observed_graph=True,
    )
    model = GraphPredictionModel(cfg=cfg).eval()
    samples = [
        {"node_features": torch.randn(n, 4), "adjacency": torch.eye(n), "labels": torch.tensor(0)}
        for n in (3, 9)
    ]
    a, b = collate_graphs(samples[:1]), collate_graphs(samples)
    b.pop("labels")
    b["node_features"][0, 3:] = 999
    b["adjacency"][0, 3:] = 1
    b["adjacency"][0, :, 3:] = 1
    with torch.inference_mode():
        torch.testing.assert_close(model(a)["logits"], model(b)["logits"][:1])


@pytest.mark.parametrize("dataset", ["forda", "imdb_binary"])
def test_standalone_prediction_without_benchmark_files(tmp_path, dataset):
    import json
    from dataclasses import asdict

    from scripts.classify import classify

    from graft_net.tasks.sequence_classification import SequenceClassificationModel

    cfg = replace(
        GraftNetConfig().smoke_test_variant(),
        num_classes=2,
        max_seq_len=17,
        spectral_input=dataset == "forda",
        observed_graph=dataset == "imdb_binary",
        node_input_dim=4,
    )
    if dataset == "forda":
        model = SequenceClassificationModel(cfg=cfg)
        records = [{"samples": list(range(500))}]
        bad = {"samples": [1]}
    else:
        model = GraphPredictionModel(cfg=cfg)
        records = [{"nodes": 1, "edges": []}, {"nodes": 3, "edges": [[0, 2]]}]
        bad = {"nodes": 3, "edges": [[0, 3]]}
    checkpoint, source, output = (tmp_path / s for s in ("model.pt", "new.jsonl", "labels.jsonl"))
    torch.save(
        {
            "model_config": asdict(cfg),
            "model_state": model.state_dict(),
            "experiment_config": {"task": {"dataset": dataset}},
        },
        checkpoint,
    )
    source.write_text("".join(json.dumps(v) + "\n" for v in records))
    classify(checkpoint, source, output)
    predictions = [json.loads(s) for s in output.read_text().splitlines()]
    assert len(predictions) == len(records)
    for row in predictions:
        assert sum(row["scores"].values()) == pytest.approx(1.0)
        assert str(row["label"]) == max(row["scores"], key=row["scores"].get)
    with pytest.raises(FileExistsError):
        classify(checkpoint, source, output)
    source.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        classify(checkpoint, source, tmp_path / "bad.jsonl")
    assert not (tmp_path / "bad.jsonl").exists()
