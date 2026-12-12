"""Check work performed as well as numerical and gradient semantics."""

from dataclasses import replace

import pytest
import torch

from graft_net.losses.load_balance import load_balance_loss
from graft_net.models.config import GraftNetConfig
from graft_net.modules.experts import GradientRoutedExperts
from graft_net.modules.predictive_attention import PredictiveAttention
from graft_net.tasks.sequence_classification import SequenceClassificationModel
from graft_net.topology.edge_scorer import MLPEdgeScorer
from graft_net.utils.tensor import pairwise_features


@pytest.mark.parametrize("training,probes,expected", [(False, None, 2), (True, 1, 3), (True, 0, 2)])
def test_sparse_dispatch_budget_and_dense_parity(training, probes, expected):
    torch.manual_seed(23)
    cfg = replace(GraftNetConfig().smoke_test_variant(), dropout=0.0)
    dense = GradientRoutedExperts(cfg)
    sparse = GradientRoutedExperts(replace(cfg, utility_probes=probes)).train(training)
    sparse.load_state_dict(dense.state_dict())
    calls = []
    for expert in sparse.experts:
        expert.register_forward_hook(lambda _m, args, _y: calls.append(len(args[0])))
    x = torch.randn(2, 6, 32, requires_grad=True)
    mask = torch.rand(2, 6) > 0.3
    ref, actual = dense(x, mask), sparse(x, mask)
    assert sum(calls) == expected * int(mask.sum())
    torch.testing.assert_close(actual.output, ref.output)
    torch.testing.assert_close(actual.expert_load, ref.expert_load)
    torch.testing.assert_close(
        torch.autograd.grad(ref.output.square().sum(), x)[0],
        torch.autograd.grad(actual.output.square().sum(), x)[0],
    )
    if training:
        slots = actual.candidate_indices
        assert slots.sort(-1).values.diff(dim=-1).gt(0).all()
        assert not actual.expert_values.requires_grad
        torch.testing.assert_close(
            actual.expert_values[mask],
            ref.expert_values.gather(2, slots[..., None].expand(-1, -1, -1, 32))[mask],
        )
    else:
        assert actual.expert_values is None


def test_sampled_top_one_supervision_and_bilinear_task_gradients():
    cfg = replace(
        GraftNetConfig().smoke_test_variant(),
        utility_probes=1,
        experts_topk=1,
        gated_attention=True,
        topology_scorer="bilinear",
        topology_topk=1,
    )
    model = SequenceClassificationModel(cfg=cfg)
    batch = {
        "inputs": torch.randn(2, 5, 32),
        "labels": torch.tensor([1, 2]),
        "attention_mask": torch.tensor([[True] * 5, [True] * 3 + [False] * 2]),
    }
    out = model(batch)
    assert out["candidate_indices"].shape == out["routing_targets"].shape == (2, 5, 2)
    (out["task_loss"] + out["grad_routing_loss"]).backward()
    for block in model.backbone.blocks:
        for layer in (
            block.experts.utility_predictor[-1],
            block.attention.head_gate,
            block.topology.edge_scorer.sender,
        ):
            assert layer.weight.grad.norm() > 0


def test_balance_uses_measured_topk_assignments():
    scores = torch.tensor([[[4.0, 1.0, 0.0]]])
    value = load_balance_loss(scores, torch.tensor([0.5, 0.5, 0.0]))
    torch.testing.assert_close(value, 1.5 * scores.softmax(-1)[..., :2].sum())


def test_factorized_mlp_matches_pairwise():
    x = torch.randn(2, 7, 8, requires_grad=True)
    scorer = MLPEdgeScorer(8, 6)
    reference = scorer.net(pairwise_features(x)).squeeze(-1)
    actual = scorer(x)
    torch.testing.assert_close(actual, reference)
    for y in (actual, reference):
        y.sum().backward()
        if y is actual:
            grad = x.grad.clone()
            x.grad = None
    torch.testing.assert_close(x.grad, grad)


@pytest.mark.parametrize("gated", [True, False])
def test_scaled_attention_matches_diagnostic_path(gated):
    cfg = replace(GraftNetConfig().smoke_test_variant(), gated_attention=gated)
    attn = PredictiveAttention(cfg).eval()
    x = torch.randn(2, 7, 32)
    mask = torch.arange(7).expand(2, 7) < 4
    fast = attn(x, mask, need_weights=False)
    assert fast.attention_weights is None
    torch.testing.assert_close(fast.attended, attn(x, mask).attended)
