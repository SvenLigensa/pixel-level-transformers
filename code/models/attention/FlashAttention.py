# Flash Attention (FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness)
# https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html
# https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html
# https://arxiv.org/abs/2205.14135

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class FlashAttention(nn.Module):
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

        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        k = k.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        # FLASH_ATTENTION corresponds to Tri Dao's Flash Attention algorithm.
        # Requires fp16 or bf16 — cast if needed and cast back after.
        input_dtype = q.dtype
        needs_cast = input_dtype not in (torch.float16, torch.bfloat16)
        if needs_cast:
            q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        if needs_cast:
            y = y.to(input_dtype)

        y = y.reshape(B, N, E)
        y = self.reprojection(y)
        return y
