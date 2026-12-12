"""Model configuration dataclasses for GRAFT-Net."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GraftNetConfig:
    """Central configuration for GRAFT-Net model and all sub-modules."""

    # Core dimensions
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    max_seq_len: int = 512
    dropout: float = 0.1

    # Predictive attention
    predictor_hidden_dim: int = 128
    predictor_depth: int = 1
    use_predictive_attention: bool = True

    # Latent topology
    topology_topk: int = 4
    topology_edge_hidden: int = 64
    use_latent_topology: bool = True

    # Gradient-routed experts
    num_experts: int = 8
    experts_topk: int = 2
    expert_hidden_dim: int = 512
    use_gradient_routing: bool = True

    # None gives the reference all-expert training target.
    utility_probes: int | None = None
    gated_attention: bool = False
    activation_checkpointing: bool = False
    inference_chunk_size: int | None = None
    topology_scorer: str = "mlp"

    # Loss weights
    lambda_future: float = 0.1
    lambda_grad: float = 0.05
    lambda_topology: float = 0.01
    lambda_balance: float = 0.01

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    use_amp: bool = False  # disabled on CPU by default

    # Misc
    seed: int = 42
    model_name: str = "graft_net"

    # Per-task overrides (set by task configs)
    task_name: str = "sequence_classification"
    num_classes: int = 10
    forecast_horizon: int = 12
    input_features: int = 7
    variate_context: int | None = None
    ridge_skip: bool = False
    observed_graph: bool = False
    query_readout: bool = False
    spectral_input: bool = False
    node_input_dim: int | None = None

    def __post_init__(self) -> None:
        positive = (
            "embed_dim",
            "num_heads",
            "num_layers",
            "max_seq_len",
            "predictor_hidden_dim",
            "predictor_depth",
            "topology_topk",
            "topology_edge_hidden",
            "num_experts",
            "experts_topk",
            "expert_hidden_dim",
            "num_classes",
            "forecast_horizon",
            "input_features",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.inference_chunk_size is not None and (
            type(self.inference_chunk_size) is not int or self.inference_chunk_size < 1
        ):
            raise ValueError("inference_chunk_size must be a positive integer")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.experts_topk > self.num_experts:
            raise ValueError("experts_topk must not exceed num_experts")
        if self.topology_scorer not in {"mlp", "bilinear"}:
            raise ValueError("topology_scorer must be mlp or bilinear")
        if self.utility_probes is not None and not (
            isinstance(self.utility_probes, int)
            and 0 <= self.utility_probes <= self.num_experts - self.experts_topk
        ):
            raise ValueError("utility_probes must be between 0 and num_experts - experts_topk")
        if self.utility_probes == 0 and self.experts_topk == 1 and self.lambda_grad > 0:
            raise ValueError("Top-1 utility supervision requires at least one probe")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.ridge_skip and self.variate_context is None:
            raise ValueError("ridge_skip requires variate tokens")
        if self.variate_context is not None and self.variate_context <= 0:
            raise ValueError("variate_context must be positive")
        if self.node_input_dim is not None and self.node_input_dim <= 0:
            raise ValueError("node_input_dim must be positive")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate and max_grad_norm must be positive")
        for name in (
            "lambda_future",
            "lambda_grad",
            "lambda_topology",
            "lambda_balance",
            "weight_decay",
            "warmup_steps",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")

    def smoke_test_variant(self) -> GraftNetConfig:
        """Return a tiny variant suitable for unit tests."""
        from dataclasses import replace

        return replace(
            self,
            embed_dim=32,
            num_heads=4,
            num_layers=2,
            predictor_hidden_dim=64,
            expert_hidden_dim=64,
            topology_topk=2,
            num_experts=4,
            max_seq_len=16,
        )
