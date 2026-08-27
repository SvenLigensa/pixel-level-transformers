# Interlaced Sparse Attention (ISA) with Relative Position Embeddings
# From the HRFormer model

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from code.utils.my_tensor import bhwc2bnc, bnc2bhwc


class InterlacedPoolAttention(nn.Module):
    """Interlaced sparse self-attention within local windows.

    Args:
        dim: Number of input channels
        num_heads: Number of attention heads
        window_size: Local window size (square)
        dropout: Dropout rate
    """

    def __init__(
        self, dim: int, num_heads: int, window_size: int, qkv_bias: bool, dropout: float
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim, bias=qkv_bias)

        # Relative position bias
        self.bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.bias_table, std=0.02)

        # Precompute position indices
        coords = torch.arange(window_size)
        coords_grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij"), dim=0)
        coords_flat = coords_grid.flatten(1)
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("position_index", rel_coords.sum(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) where N = H * W
            H, W: Spatial dimensions
        Returns:
            y: (B, N, C)
        """
        ws = self.window_size
        # Reshape
        x = bnc2bhwc(x)
        B, H, W, C = x.shape

        # Pad
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(
                x,
                (0, 0, pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
            )
        H_pad, W_pad = H + pad_h, W + pad_w

        nh, nw = H_pad // ws, W_pad // ws
        x = x.view(B, nh, ws, nw, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # (B, nh, nw, ws, ws, C)
        x = x.view(B * nh * nw, ws * ws, C)  # (BW, L, C)
        BHW, L, _ = x.shape

        qkv = self.qkv(x).reshape(BHW, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)  # (BW, num_heads, L, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Add relative position bias
        bias = self.bias_table[self.position_index.view(-1)]
        bias = bias.view(L, L, self.num_heads).permute(2, 0, 1)
        # Not possible to use SDPA-kernel due to additive bias
        attn = attn + bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        y = attn @ v  # (BW, num_heads, L, head_dim)
        y = y.transpose(1, 2).reshape(BHW, L, C)
        y = self.proj(y)
        y = self.dropout(y)

        # Reverse with view operations
        y = y.view(B, nh, nw, ws, ws, C)
        y = y.permute(0, 1, 3, 2, 4, 5).contiguous()
        y = y.view(B, H_pad, W_pad, C)

        if pad_h or pad_w:
            y = y[
                :,
                pad_h // 2 : H_pad - (pad_h - pad_h // 2),
                pad_w // 2 : W_pad - (pad_w - pad_w // 2),
                :,
            ]

        y = bhwc2bnc(y)
        return y
