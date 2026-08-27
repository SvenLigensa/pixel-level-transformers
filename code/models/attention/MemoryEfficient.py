# Memory-Efficient (Full) Attention using Lazy Softmax (Self-attention Does Not Need O(n^2) Memory)
# https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html
# https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html
# https://pytorch.org/blog/out-of-the-box-acceleration/

import torch
import torch.nn as nn
import torch.nn.functional as F

# Scaled Dot-Product Attention (SDPA) from PyTorch
from torch.nn.attention import SDPBackend, sdpa_kernel


class MemoryEfficientAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, dropout: float):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.dropout_p = dropout
        self.head_dim = dim // num_heads

        self.to_qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.reprojection = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, E)
        y.shape: (B, N, E)
        """
        B, N, E = x.shape

        qkv = self.to_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        # `view()` here slightly more efficient than `reshape()`
        # because we know tensor is contiguous
        # Afterwards, we need to make it contiguous again that the
        # EFFICIENT_ATTENTION kernel can be used!
        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        k = k.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        # EFFICIENT_ATTENTION corresponds to Memory-Efficient Attention
        # Other available backends: MATH, FLASH_ATTENTION
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        y = y.reshape(B, N, E)
        y = self.reprojection(y)
        return y
