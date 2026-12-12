"""Challenge controls exclude frequency shortcuts and preserve symmetry."""

import pytest
import torch

from graft_net.data.relational import AssociativeRecall, EdgeMatch
from graft_net.train.trainer import Trainer
from tests.integration.test_experiment_factory import compose_test_config


def test_recall_answer_is_bound_to_query_and_histogram_is_fixed():
    data = AssociativeRecall(50, 9, 16, 4, 42)
    for sample in data:
        tokens = sample["inputs"]
        match = tokens[:-1, :8] @ tokens[-1, :8]
        assert match.sum() == 1
        assert tokens[match.argmax(), 8:].argmax() == sample["labels"]
        assert (tokens[:, 8:12].sum(0) == 2).all()


def test_edge_labels_require_graph():
    data = EdgeMatch(40, 8, 12)
    for sample in data:
        x, edges = sample["node_features"], sample["adjacency"]
        assert (x.sum(0) == 4).all()
        assert (edges.sum(0) == 1).all()
        assert torch.equal(edges, edges.T)
        assert torch.equal(x, edges @ x) == (sample["labels"] == 0)


@pytest.mark.parametrize("task", ["recall", "edge_match"])
@pytest.mark.parametrize(
    "model", ["graft_net", "transformer", "graph_transformer", "moe_transformer"]
)
def test_relabeling_invariance_and_training(tmp_path, task, model):
    cfg = compose_test_config(
        tmp_path, ["model=efficient", f"task={task}", f"model.model_name={model}"]
    )
    trainer = Trainer.from_config(cfg)
    trainer.train(1)
    network = trainer.model.eval()
    batch = next(iter(trainer.val_loader))
    perm = torch.randperm(8)
    if task == "recall":
        changed = {**batch, "inputs": batch["inputs"][:, [*perm, 8]]}
    else:
        changed = {
            **batch,
            "node_features": batch["node_features"][:, perm],
            "adjacency": batch["adjacency"][:, perm][:, :, perm],
        }
    with torch.no_grad():
        original = network(batch)["logits"]
        torch.testing.assert_close(original, network(changed)["logits"], atol=2e-6, rtol=2e-5)
        if task == "edge_match":
            no_edges = network({**batch, "adjacency": torch.zeros_like(batch["adjacency"])})[
                "logits"
            ]
            assert torch.allclose(original, no_edges) == (
                model in ("transformer", "moe_transformer")
            )
