"""
Vanilla ViT-B/16 backbone shared by the DPT and Depth Anything V2 baselines.
Adapted for 12-channel Sentinel-2 input; trained from scratch (no pretrained weights).
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# LayerScale — DINOv2 / Depth Anything V2 training stabiliser
# ---------------------------------------------------------------------------


class LayerScale(nn.Module):
    """Per-channel diagonal scaling applied after each residual branch."""

    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


# ---------------------------------------------------------------------------
# DropPath (stochastic depth) — DINOv2 regularisation
# ---------------------------------------------------------------------------


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    # Per-sample mask, broadcast over spatial/sequence dims
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = torch.floor(torch.rand(shape, dtype=x.dtype, device=x.device) + keep_prob)
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training)


# ---------------------------------------------------------------------------
# ViT building blocks
# ---------------------------------------------------------------------------


class _Attention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(x, x, x, need_weights=False)
        return out


class _MLP(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Block(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
        ls_init: float = 1e-5,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = _Attention(embed_dim, num_heads)
        self.ls1 = LayerScale(embed_dim, init_values=ls_init)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = _MLP(embed_dim, mlp_ratio)
        self.ls2 = LayerScale(embed_dim, init_values=ls_init)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x


class VisionTransformer(nn.Module):
    """
    Vanilla ViT-B/16 with a Conv2d patch embedding adapted for arbitrary input channels.
    Returns intermediate-layer token sequences at the requested hook indices.
    No CLS token (only patch tokens are consumed by the DPT head).

    LayerScale (init=1e-5) and linearly-scheduled DropPath match the DINOv2 training recipe.
    """

    def __init__(
        self,
        img_size: int = 512,
        patch_size: int = 16,
        in_channels: int = 12,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        hook_indices: list[int] = None,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        if hook_indices is None:
            hook_indices = [2, 5, 8, 11]
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.hook_indices = set(hook_indices)

        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, embed_dim))

        # Linearly-increasing drop-path schedule as in DINOv2
        dpr = [drop_path_rate * i / (depth - 1) for i in range(depth)]
        self.blocks = nn.ModuleList([
            _Block(embed_dim, num_heads, mlp_ratio, drop_path_rate=dpr[i])
            for i in range(depth)
        ])

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        x: (B, C, H, W)
        returns: list of (B, N, embed_dim) at hook_indices, in ascending block order
        """
        x = self.patch_embed(x)               # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)      # (B, N, embed_dim)
        x = x + self.pos_embed

        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.hook_indices:
                features.append(x)
        return features
