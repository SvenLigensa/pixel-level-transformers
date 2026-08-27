import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, to_2tuple
from torch.nn.attention import SDPBackend, sdpa_kernel

from code.config import CONFIG
from code.models.transformer_layers import Mlp, PatchExpand2D
from code.utils.my_tensor import bchw2bnc, bnc2bchw


class CatKey(nn.Module):
    def __init__(self, config: CONFIG):
        super().__init__()

        self.num_stages = len(config.MODEL.ENCODER.DEPTHS)
        dim = config.MODEL.ENCODER.EMBED_DIM

        # Pooling to lowest resolution
        self.pool_list = nn.ModuleList(
            [
                nn.AvgPool2d(
                    2 ** (self.num_stages - 1 - i),
                    2 ** (self.num_stages - 1 - i),
                    ceil_mode=True,
                )
                for i in range(self.num_stages - 1)
            ]
        )
        # Channel-wise linear transformation after pooling
        self.sr_list = nn.ModuleList(
            [
                nn.Conv2d(2**i * dim, 2**i * dim, kernel_size=1, stride=1)
                for i in range(self.num_stages - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: 4 * (B, N_i, C_i)
        y.shape: (B, N_4, sum(C_i))
        """
        x = [bnc2bchw(t) for t in x]
        y = [
            self.sr_list[i](self.pool_list[i](x[i])) for i in range(self.num_stages - 1)
        ]
        y.append(x[-1])  # Add finest level (no pooling)
        y = [bchw2bnc(t) for t in y]
        return torch.cat(y, dim=2)


class EfficientCrossAttention(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        dim_q = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        dim_kv = 15 * config.MODEL.ENCODER.EMBED_DIM
        self.h = config.MODEL.DECODER.UMIXFORMER.NUM_HEADS[idx]
        self.head_dim = dim_q // self.h

        qkv_bias = config.MODEL.ATTENTION.QKV_BIAS
        self.attn_drop = config.MODEL.ATTENTION.DROP_RATE

        assert (
            dim_q % self.h == 0
        ), f"dim {dim_q} should be divisible by number of attention heads {self.h}."

        self.q = nn.Linear(dim_q, dim_q, bias=qkv_bias)
        self.kv = nn.Linear(dim_kv, dim_q * 2, bias=qkv_bias)
        self.norm_y = nn.LayerNorm(dim_kv)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim_q, dim_q)
        self.proj_drop = nn.Dropout(config.MODEL.DROP_RATE)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B1, N1, C1 = x.shape

        # Compute q from x
        q = self.q(x)
        y = self.act(self.norm_y(y))
        kv = self.kv(y)
        k, v = torch.chunk(kv, 2, dim=-1)

        q = q.view(B1, N1, self.h, self.head_dim).permute(0, 2, 3, 1).contiguous()
        k = k.view(B1, -1, self.h, self.head_dim).permute(0, 2, 3, 1).contiguous()
        v = v.view(B1, -1, self.h, self.head_dim).permute(0, 2, 3, 1).contiguous()
        # Independent softmax along feature/spatial dims
        q = F.softmax(q, dim=-2)  # Softmax over channels (d_k)
        k = F.softmax(k, dim=-1)  # Softmax over spatial positions (L)

        # Compute key-context
        context = k @ v.transpose(-2, -1)  # (B, h, d_k, d_v)
        # Apply query to context
        attn_out = q.transpose(-2, -1) @ context  # (B, h, L, d_v)

        out = attn_out.reshape(B1, N1, C1)
        out = self.proj(out)

        return out


class CrossAttention(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        dim_q = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        dim_kv = 15 * config.MODEL.ENCODER.EMBED_DIM
        self.h = config.MODEL.DECODER.UMIXFORMER.NUM_HEADS[idx]
        self.head_dim = dim_q // self.h

        qkv_bias = config.MODEL.ATTENTION.QKV_BIAS
        self.attn_drop = config.MODEL.ATTENTION.DROP_RATE

        assert (
            dim_q % self.h == 0
        ), f"dim {dim_q} should be divisible by number of attention heads {self.h}."

        self.q = nn.Linear(dim_q, dim_q, bias=qkv_bias)
        self.kv = nn.Linear(dim_kv, dim_q * 2, bias=qkv_bias)
        self.norm_y = nn.LayerNorm(dim_kv)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim_q, dim_q)
        self.proj_drop = nn.Dropout(config.MODEL.DROP_RATE)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B1, N1, C1 = x.shape

        # Compute q from x
        q = self.q(x)
        y = self.act(self.norm_y(y))
        kv = self.kv(y)
        k, v = torch.chunk(kv, 2, dim=-1)

        q = q.view(B1, N1, self.h, self.head_dim).permute(0, 2, 1, 3).contiguous()
        k = k.view(B1, -1, self.h, self.head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.view(B1, -1, self.h, self.head_dim).permute(0, 2, 1, 3).contiguous()

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop if self.training else 0.0,
                is_causal=False,
            )

        out = attn_out.transpose(1, 2).reshape(B1, N1, C1)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out


class FlashCrossAttention(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        dim_q = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        dim_kv = 15 * config.MODEL.ENCODER.EMBED_DIM
        self.h = config.MODEL.DECODER.UMIXFORMER.NUM_HEADS[idx]
        self.head_dim = dim_q // self.h

        qkv_bias = config.MODEL.ATTENTION.QKV_BIAS
        self.attn_drop = config.MODEL.ATTENTION.DROP_RATE

        assert (
            dim_q % self.h == 0
        ), f"dim {dim_q} should be divisible by number of attention heads {self.h}."

        self.q = nn.Linear(dim_q, dim_q, bias=qkv_bias)
        self.kv = nn.Linear(dim_kv, dim_q * 2, bias=qkv_bias)
        self.norm_y = nn.LayerNorm(dim_kv)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim_q, dim_q)
        self.proj_drop = nn.Dropout(config.MODEL.DROP_RATE)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B1, N1, C1 = x.shape

        q = self.q(x)
        y = self.act(self.norm_y(y))
        kv = self.kv(y)
        k, v = torch.chunk(kv, 2, dim=-1)

        q = q.view(B1, N1, self.h, self.head_dim).permute(0, 2, 1, 3).contiguous()
        k = k.view(B1, -1, self.h, self.head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.view(B1, -1, self.h, self.head_dim).permute(0, 2, 1, 3).contiguous()

        # Flash Attention requires fp16 or bf16 — cast if needed and restore after.
        input_dtype = q.dtype
        needs_cast = input_dtype not in (torch.float16, torch.bfloat16)
        if needs_cast:
            q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop if self.training else 0.0,
                is_causal=False,
            )

        if needs_cast:
            attn_out = attn_out.to(input_dtype)

        out = attn_out.transpose(1, 2).reshape(B1, N1, C1)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out


class WindowCrossAttention(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        dim_q = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        dim_kv = 15 * config.MODEL.ENCODER.EMBED_DIM
        self.h = config.MODEL.DECODER.UMIXFORMER.NUM_HEADS[idx]
        self.head_dim = dim_q // self.h
        self.window_size = config.MODEL.ATTENTION.WINDOW.SIZE

        num_stages = len(config.MODEL.ENCODER.DEPTHS)
        self.H_q = config.DATA.IMG_SIZE // config.MODEL.ENCODER.PATCH_SIZE // (2**idx)
        self.H_kv = (
            config.DATA.IMG_SIZE
            // config.MODEL.ENCODER.PATCH_SIZE
            // (2 ** (num_stages - 1))
        )

        qkv_bias = config.MODEL.ATTENTION.QKV_BIAS
        self.attn_drop = config.MODEL.ATTENTION.DROP_RATE

        assert (
            dim_q % self.h == 0
        ), f"dim {dim_q} should be divisible by number of attention heads {self.h}."

        self.q = nn.Linear(dim_q, dim_q, bias=qkv_bias)
        self.kv = nn.Linear(dim_kv, dim_q * 2, bias=qkv_bias)
        self.norm_y = nn.LayerNorm(dim_kv)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim_q, dim_q)
        self.proj_drop = nn.Dropout(config.MODEL.DROP_RATE)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, N_q, C_q = x.shape
        ws = self.window_size
        H_q = self.H_q

        q = self.q(x)
        y = self.act(self.norm_y(y))
        kv = self.kv(y)
        k, v = torch.chunk(kv, 2, dim=-1)  # each (B, N_kv, C_q)

        # Upsample K/V from coarse resolution to Q resolution when they differ.
        if self.H_q != self.H_kv:
            k = (
                F.interpolate(
                    k.transpose(1, 2).reshape(B, C_q, self.H_kv, self.H_kv),
                    size=(H_q, H_q),
                    mode="bilinear",
                    align_corners=False,
                )
                .reshape(B, C_q, N_q)
                .transpose(1, 2)
            )
            v = (
                F.interpolate(
                    v.transpose(1, 2).reshape(B, C_q, self.H_kv, self.H_kv),
                    size=(H_q, H_q),
                    mode="bilinear",
                    align_corners=False,
                )
                .reshape(B, C_q, N_q)
                .transpose(1, 2)
            )

        # Reshape to spatial grid (B, H, W, C) — images are always square.
        q = q.reshape(B, H_q, H_q, C_q)
        k = k.reshape(B, H_q, H_q, C_q)
        v = v.reshape(B, H_q, H_q, C_q)

        # Pad spatial dims to a multiple of window_size.
        pad = (ws - H_q % ws) % ws
        if pad:
            q = F.pad(q, (0, 0, 0, pad, 0, pad))
            k = F.pad(k, (0, 0, 0, pad, 0, pad))
            v = F.pad(v, (0, 0, 0, pad, 0, pad))
        H_pad = H_q + pad
        nw = H_pad // ws  # windows per spatial dimension

        # Partition into windows: (B*nw^2, ws^2, C).
        def _to_windows(t):
            return (
                t.reshape(B, nw, ws, nw, ws, C_q)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(B * nw * nw, ws * ws, C_q)
            )

        Bw, L = B * nw * nw, ws * ws
        q = _to_windows(q).view(Bw, L, self.h, self.head_dim).permute(0, 2, 1, 3)
        k = _to_windows(k).view(Bw, L, self.h, self.head_dim).permute(0, 2, 1, 3)
        v = _to_windows(v).view(Bw, L, self.h, self.head_dim).permute(0, 2, 1, 3)

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop if self.training else 0.0,
                is_causal=False,
            )

        out = attn_out.permute(0, 2, 1, 3).reshape(Bw, L, C_q)

        # Reassemble windows back to spatial grid.
        out = (
            out.reshape(B, nw, nw, ws, ws, C_q)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B, H_pad, H_pad, C_q)
        )
        if pad:
            out = out[:, :H_q, :H_q, :]

        out = out.reshape(B, N_q, C_q)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class DecoderBlock(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        dim1 = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        dim2 = 15 * config.MODEL.ENCODER.EMBED_DIM
        drop_path_p = config.MODEL.DROP_PATH_RATE

        self.pre_ln = config.MODEL.DECODER.UMIXFORMER.PRE_NORM

        self.norm1 = nn.LayerNorm(dim1)
        self.norm2 = nn.LayerNorm(dim2)
        self.norm3 = nn.LayerNorm(dim1)

        attn_type = config.MODEL.DECODER.UMIXFORMER.ATTENTION_TYPE
        if attn_type == "Flash":
            self.attn = FlashCrossAttention(config, idx)
        elif attn_type == "Efficient":
            self.attn = EfficientCrossAttention(config, idx)
        elif attn_type == "Window":
            self.attn = WindowCrossAttention(config, idx)
        elif attn_type == "Full":
            self.attn = CrossAttention(config, idx)
        elif config.MODEL.ATTENTION.TYPE == "FlashAttention":
            # Legacy: encoder flash attention → flash cross attention.
            self.attn = FlashCrossAttention(config, idx)
        elif config.MODEL.DECODER.UMIXFORMER.EFFICIENT:
            # Legacy: EFFICIENT flag.
            self.attn = EfficientCrossAttention(config, idx)
        else:
            self.attn = CrossAttention(config, idx)

        self.drop_path = DropPath(drop_path_p) if drop_path_p > 0.0 else nn.Identity()
        self.mlp = Mlp(config, idx, is_encoder=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, C)
        out.shape: (B, N, C)
        """
        if self.pre_ln:
            # Pre-LN configuration
            x = x + self.drop_path(self.attn(self.norm1(x), self.norm2(y)))
            x = x + self.drop_path(self.mlp(self.norm3(x)))
        else:
            # Post-LN configuration
            x = self.norm1(x)
            y = self.norm2(y)
            x = x + self.drop_path(self.attn(x, y))
            x = self.norm3(x)
            x = x + self.drop_path(self.mlp(x))

        return x


class UMixFormerHead(nn.Module):
    def __init__(self, config: CONFIG):
        super().__init__()

        self.num_stages = len(config.MODEL.ENCODER.DEPTHS)
        dim = config.MODEL.DECODER.UMIXFORMER.EMBED_DIM
        self.patch_resolution = config.DATA.IMG_SIZE // config.MODEL.ENCODER.PATCH_SIZE

        self.cat_key_layers = nn.ModuleList(
            [CatKey(config) for _ in range(self.num_stages)]
        )
        self.decoder_blocks = nn.ModuleList(
            [DecoderBlock(config, idx) for idx in range(self.num_stages)]
        )

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(
                in_channels=(2**self.num_stages - 1) * config.MODEL.ENCODER.EMBED_DIM,
                out_channels=dim,
                kernel_size=1,
            ),
            nn.SyncBatchNorm(dim),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout2d(config.MODEL.DROP_RATE)

        self.learned_upsample = config.MODEL.LEARNED_UPSAMPLE
        if self.learned_upsample:
            num_expands = int(math.log2(config.MODEL.ENCODER.PATCH_SIZE))
            self.upsample_layers = nn.ModuleList()
            current_dim = dim
            for _ in range(num_expands):
                self.upsample_layers.append(PatchExpand2D(current_dim))
                current_dim = current_dim // 2
            pred_dim = current_dim
        else:
            pred_dim = dim

        self.linear_pred = nn.Conv2d(
            in_channels=pred_dim, out_channels=1, kernel_size=1
        )

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """
        x.shape: 4 * (B, N_i, C_i)
        y.shape: (B, H, W)
        """
        H_out, W_out = to_2tuple(self.patch_resolution)
        for idx in reversed(range(self.num_stages)):
            multilevel_fused = self.cat_key_layers[idx](x)
            x[idx] = self.decoder_blocks[idx](x[idx], multilevel_fused)

        x = [bnc2bchw(x_) for x_ in x]
        x = [
            F.interpolate(x_, size=(H_out, W_out), mode="bilinear", align_corners=False)
            for x_ in x
        ]

        _x = self.linear_fuse(torch.cat(x, dim=1))

        if self.learned_upsample:
            _x = bchw2bnc(_x)
            for upsample in self.upsample_layers:
                _x = upsample(_x)
            _x = bnc2bchw(_x)

        _x = self.linear_pred(self.dropout(_x))
        y = _x.squeeze(1)
        return y
