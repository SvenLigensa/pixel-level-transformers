# Wrapper for PyTorch's `nn.MultiheadAttention`
# https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
# Baseline for comparison with other attention mechanisms

import torch
import torch.nn as nn


class FullAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, dropout: float):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            bias=qkv_bias,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, E)
        y.shape: (B, N, E)
        """
        y, _ = self.mha(x, x, x)
        return y
