# Code adapted from original CSWin Transformer implementation:
# https://github.com/microsoft/CSWin-Transformer/blob/main/models/cswin.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CSWinAttention(nn.Module):
    """
    Cross-Shaped Window Attention (CSWin)
    Implements Locality Enhanced Positional Encoding (LePE).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        img_size: int,
        split_size: int,
        qkv_bias: bool,
        dropout: float,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.H = img_size
        self.W = img_size
        self.split_size = split_size

        self.num_heads_half = num_heads // 2
        self.dim_half = dim // 2
        self.scale = self.dim_half**-0.5

        assert num_heads % 2 == 0, "num_heads must be divisible by 2"

        self.h_params = {
            "h_split": self.H,
            "w_split": split_size,
            "nh": 1,
            "nw": self.W // split_size,
        }
        self.v_params = {
            "h_split": split_size,
            "w_split": self.W,
            "nh": self.H // split_size,
            "nw": 1,
        }

        self.to_qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # Depthwise conv for LePE (locality enhanced positional encoding)
        self.get_lepe = nn.Conv2d(
            self.dim_half,
            self.dim_half,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=self.dim_half,
        )
        self.dropout = nn.Dropout(dropout)
        self.reprojection = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, E)
        """
        B, L, E = x.shape
        H, W = self.H, self.W
        assert L == H * W, f"Input length {L} must equal H*W ({H*W})"

        # Pad to make H and W divisible by split_size
        pad_h = (self.split_size - H % self.split_size) % self.split_size
        pad_w = (self.split_size - W % self.split_size) % self.split_size
        if pad_h > 0 or pad_w > 0:
            x = x.view(B, H, W, E)
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
            H, W = x.shape[1], x.shape[2]
            x = x.view(B, H * W, E)

        # Store to restore after padding
        orig_H, orig_W = self.H, self.W
        self.H, self.W = H, W

        # === Recompute h_params / v_params for new (possibly padded) H,W ===
        self.h_params = {
            "h_split": self.H,
            "w_split": self.split_size,
            "nh": 1,
            "nw": self.W // self.split_size,
        }
        self.v_params = {
            "h_split": self.split_size,
            "w_split": self.W,
            "nh": self.H // self.split_size,
            "nw": 1,
        }

        # Preallocate output for performance
        x_out = torch.empty(B, H * W, E, device=x.device, dtype=x.dtype)

        qkv = self.to_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        # Split q, k, v into horizontal and vertical parts
        q_h, q_v = q[:, :, : self.dim_half], q[:, :, self.dim_half :]
        k_h, k_v = k[:, :, : self.dim_half], k[:, :, self.dim_half :]
        v_h, v_v = v[:, :, : self.dim_half], v[:, :, self.dim_half :]

        # Horizontal attention
        qh = self._im2cswin(q_h, self.H, self.split_size, self.num_heads_half)
        kh = self._im2cswin(k_h, self.H, self.split_size, self.num_heads_half)
        v_h_window, lepe_h = self._get_lepe(v_h, vertical=False)
        qh = qh * self.scale
        attn_h = qh @ kh.transpose(-2, -1)
        attn_h = self.dropout(F.softmax(attn_h, dim=-1))
        x_h = (attn_h @ v_h_window) + lepe_h
        x_h = x_h.transpose(1, 2).reshape(-1, self.H * self.split_size, self.dim_half)
        x_h = self._windows2img(x_h, self.H, self.split_size, self.H, self.W).view(
            B, -1, self.dim_half
        )

        # Vertical attention
        qv = self._im2cswin(q_v, self.split_size, self.W, self.num_heads_half)
        kv = self._im2cswin(k_v, self.split_size, self.W, self.num_heads_half)
        v_v_window, lepe_v = self._get_lepe(v_v, vertical=True)
        qv = qv * self.scale
        attn_v = qv @ kv.transpose(-2, -1)
        attn_v = self.dropout(F.softmax(attn_v, dim=-1))
        x_v = (attn_v @ v_v_window) + lepe_v
        x_v = x_v.transpose(1, 2).reshape(-1, self.split_size * self.W, self.dim_half)
        x_v = self._windows2img(x_v, self.split_size, self.W, self.H, self.W).view(
            B, -1, self.dim_half
        )

        x_out[..., : self.dim_half] = x_h
        x_out[..., self.dim_half :] = x_v
        x = self.reprojection(x_out)

        # --- UNPAD back to original size if needed ---
        if pad_h > 0 or pad_w > 0:
            x = x.view(B, H, W, E)
            x = x[:, :orig_H, :orig_W, :].contiguous()
            x = x.view(B, orig_H * orig_W, E)

        # Restore original H, W attributes
        self.H, self.W = orig_H, orig_W

        # Restore original h_params / v_params
        self.h_params = {
            "h_split": self.H,
            "w_split": self.split_size,
            "nh": 1,
            "nw": self.W // self.split_size,
        }
        self.v_params = {
            "h_split": self.split_size,
            "w_split": self.W,
            "nh": self.H // self.split_size,
            "nw": 1,
        }

        return x

    def _get_lepe(self, x, vertical=False):
        """Compute Locality Enhanced Positional Encoding (LePE)."""
        B, L, E = x.shape
        H, W = self.H, self.W
        head_dim = E // self.num_heads_half

        params = self.v_params if vertical else self.h_params
        hs, ws, nh, nw = (
            params["h_split"],
            params["w_split"],
            params["nh"],
            params["nw"],
        )

        # Step 1: reshape to local windows
        x = x.view(B, H, W, E)
        x = x.view(B, nh, hs, nw, ws, E)
        x = x.permute(0, 1, 3, 5, 2, 4).reshape(B * nh * nw, E, hs, ws)

        # Step 2: Apply depthwise conv for LePE
        lepe = self.get_lepe(x)

        # Step 3: Split into heads
        x = x.reshape(B * nh * nw, self.num_heads_half, head_dim, hs * ws).transpose(
            2, 3
        )
        lepe = lepe.view(B * nh * nw, self.num_heads_half, head_dim, hs * ws).transpose(
            2, 3
        )

        return x, lepe

    def _im2cswin(self, x, H_sp, W_sp, num_heads):
        """
        Splits the input sequence (B, L, C) into cross-shaped windows for attention.
        Returns: (B * num_windows, num_heads, window_size^2, head_dim)
        """
        B, L, E = x.shape
        H, W = self.H, self.W
        head_dim = E // num_heads
        nh = H // H_sp
        nw = W // W_sp

        x = x.view(B, nh, H_sp, nw, W_sp, E)
        # Merge window dims and heads
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * nh * nw, H_sp * W_sp, E)
        # Split for heads
        x = x.view(B * nh * nw, H_sp * W_sp, num_heads, head_dim).permute(0, 2, 1, 3)
        return x

    def _windows2img(self, windows, H_sp, W_sp, H, W):
        """Merge windows back to full image."""
        nh = H // H_sp
        nw = W // W_sp
        return rearrange(
            windows,
            "(b nh nw) (hs ws) c -> b (nh hs) (nw ws) c",
            nh=nh,
            nw=nw,
            hs=H_sp,
            ws=W_sp,
        )
