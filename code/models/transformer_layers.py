import torch
import torch.nn as nn
from einops import rearrange
from timm.layers import DropPath
from torch.utils.checkpoint import checkpoint

from code.config import CONFIG
from code.models.attention import build_attention
from code.utils.my_tensor import bchw2bnc, bnc2bchw, bnc2bhwc


class Mlp(nn.Module):
    """FFN/Mix-FFN module."""

    def __init__(self, config: CONFIG, idx: int, is_encoder: bool):
        super().__init__()

        dim = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        hidden_dim = dim * config.MODEL.MLP_RATIO

        self.use_dwconv = (
            config.MODEL.ENCODER.USE_DWCONV
            if is_encoder
            else config.MODEL.DECODER.USE_DWCONV
        )

        self.fc1 = nn.Linear(dim, hidden_dim)
        if self.use_dwconv:
            self.dwconv = nn.Conv2d(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
                groups=hidden_dim,
            )
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(config.MODEL.DROP_RATE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, C)
        out.shape: (B, N, C)
        """
        x = self.fc1(x)
        if self.use_dwconv:
            x = bnc2bchw(x)
            x = self.dwconv(x)
            x = bchw2bnc(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, config: CONFIG):
        super().__init__()

        patch_size = config.MODEL.ENCODER.PATCH_SIZE
        assert patch_size == 1 or patch_size % 2 == 0, "Patch size must be 2**i, i in ℕ"

        embed_dim = config.MODEL.ENCODER.EMBED_DIM
        self.proj = nn.Conv2d(
            config.DATA.NUM_CHANNELS,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, C, H, W)
        out.shape: (B, N, d_model) with N = (H*W)/(P^2)
        """
        x = self.proj(x)
        x = bchw2bnc(x)
        x = self.norm(x)
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        patch_size = (2 * config.MODEL.ENCODER.PATCH_SIZE - 1) if idx == 0 else 3
        embed_dim = 2**idx * config.MODEL.ENCODER.EMBED_DIM
        stride = config.MODEL.ENCODER.PATCH_SIZE if idx == 0 else 2
        assert stride == 1 or stride % 2 == 0, "Patch size must be 2**i, i in ℕ"
        in_channels = (
            config.DATA.NUM_CHANNELS
            if idx == 0
            else 2 ** (idx - 1) * config.MODEL.ENCODER.EMBED_DIM
        )

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=(patch_size // 2, patch_size // 2),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, C, H, W)
        out.shape: (B, N, d_model) with N = (H*W)/(P^2)
        """
        x = self.proj(x)
        x = bchw2bnc(x)
        x = self.norm(x)
        return x


class PatchMerging(nn.Module):
    def __init__(self, config: CONFIG, idx: int):
        super().__init__()

        dim = int(config.MODEL.ENCODER.EMBED_DIM * 2**idx)
        patch_size = config.MODEL.ENCODER.PATCH_SIZE
        img_size = config.DATA.IMG_SIZE
        self.input_resolution = img_size // patch_size // (2**idx)

        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape:   (B, N, C)
                -> (B, H, W, C)
                -> (B, H/2, W/2, 4*C)
        out.shape: (B, H/2, W/2, 2*C)
        """
        x = bnc2bhwc(x)
        B, H, _, C = x.shape
        assert H % 2 == 0, f"Image dimensions not even: {H}"
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchExpand(nn.Module):
    def __init__(self, config: CONFIG, stage_idx: int):
        super().__init__()

        dim = int(config.MODEL.ENCODER.EMBED_DIM * 2**stage_idx)

        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.expand(x)
        B, _, C = x.shape
        x = bnc2bhwc(x)
        x = rearrange(x, "b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=2, p2=2, c=C // 4)
        x = x.view(B, -1, C // 4)
        x = self.norm(x)
        return x


class PatchExpand2D(nn.Module):
    """PatchExpand parameterized by dim only (not tied to config/stage_idx)."""

    def __init__(self, dim: int):
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.expand(x)
        B, _, C = x.shape
        x = bnc2bhwc(x)
        x = rearrange(x, "b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=2, p2=2, c=C // 4)
        x = x.view(B, -1, C // 4)
        x = self.norm(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(
        self, config: CONFIG, stage_idx: int, block_idx: int, is_encoder: bool
    ):
        super().__init__()

        dim = int(config.MODEL.ENCODER.EMBED_DIM * 2**stage_idx)
        # Drop path rate (stochastic depth)
        depths = (
            config.MODEL.ENCODER.DEPTHS
            if is_encoder
            else config.MODEL.DECODER.SWINUNET.DEPTHS
        )
        dpr = [
            x.item()
            for x in torch.linspace(0, config.MODEL.DROP_PATH_RATE, sum(depths))
        ]
        drop_path = dpr[sum(depths[:stage_idx]) + block_idx]

        self.attn = build_attention(config, dim, stage_idx, block_idx)
        self.norm1 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(config, stage_idx, is_encoder=is_encoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, C)
        out.shape: (B, N, C)
        """
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Stage(nn.Module):
    def __init__(self, config: CONFIG, stage_idx: int, is_encoder: bool):
        super().__init__()
        self.use_checkpoint = config.TRAIN.USE_CHECKPOINT

        if is_encoder:
            depth = config.MODEL.ENCODER.DEPTHS[stage_idx]
        else:
            depth = config.MODEL.DECODER.SWINUNET.DEPTHS[-stage_idx - 1]

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(config, stage_idx, block_idx, is_encoder)
                for block_idx in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, C)
        out.shape: (B, N, C)
        """
        cp_mode = self.use_checkpoint

        # Block-level checkpointing
        if cp_mode == 1 and self.training:
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=False)

        # Stage-level checkpointing
        elif cp_mode == 2 and self.training:
            x = checkpoint(self._forward_stage, x, use_reentrant=False)

        # No checkpointing
        else:
            for blk in self.blocks:
                x = blk(x)

        return x

    def _forward_stage(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x
