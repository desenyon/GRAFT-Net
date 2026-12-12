"""Layer normalization with a replayable backward path on Apple GPUs."""

import torch
from torch import Tensor, nn


class LayerNorm(nn.LayerNorm):
    """Normalize one feature axis. Keep the standard weight and bias layout."""

    def __init__(self, width: int) -> None:
        super().__init__(width)

    def forward(self, x: Tensor) -> Tensor:
        if x.device.type != "mps":
            return super().forward(x)
        # PyTorch 2.10's native MPS backward varied across identical resumes
        # and yielded nonfinite gradients in deterministic mode on the smoke run.
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        centered = values - values.mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight + self.bias).to(x.dtype)
