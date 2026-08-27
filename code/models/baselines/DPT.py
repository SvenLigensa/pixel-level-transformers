# **Dense Prediction Transformer** (DPT) baseline for canopy height prediction
# Paper (Ranftl 2021): https://ieeexplore.ieee.org/document/9711226
# Reference Implementation: https://github.com/isl-org/DPT
#
# Encoder: vanilla ViT-B/16 with 12-channel Sentinel-2 patch embedding, random init.
# Decoder: Reassemble blocks → scratch channel projections → FeatureFusionBlocks → output head.
# Reassemble mirrors the original: 1×1 proj (768→features[i]) then spatial resample.
# Hooks at transformer blocks [2, 5, 8, 11] (ViT-B default from the DPT paper).

import torch
import torch.nn as nn
import torch.nn.functional as F

from code.config import CONFIG

from ._vit_backbone import VisionTransformer

_HOOK_INDICES = [2, 5, 8, 11]
_PATCH_SIZE = 16
_EMBED_DIM = 768
_FEATURES = 256  # DPT decoder feature dimension
# Per-scale bottleneck channels (768→features[i]) before spatial resampling,
# matching _make_vit_b16_backbone in the original DPT codebase.
_INTERMEDIATE_FEATURES = [96, 192, 384, 768]


# ---------------------------------------------------------------------------
# Reassemble: token sequences → spatial feature maps at different scales
# ---------------------------------------------------------------------------


class _Reassemble(nn.Module):
    """
    Reshapes (B, N, C) to (B, C, patch_h, patch_w), projects to out_features via
    1×1 conv (matching original DPT), then resizes:
      scale > 1  — ConvTranspose2d upsample
      scale = 1  — identity
      scale < 1  — strided 3×3 conv
    """

    def __init__(
        self,
        embed_dim: int,
        out_features: int,
        patch_h: int,
        patch_w: int,
        scale: float,
    ):
        super().__init__()
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.proj = nn.Conv2d(embed_dim, out_features, kernel_size=1)
        if scale > 1.0:
            kernel = int(round(scale))
            self.resample = nn.ConvTranspose2d(
                out_features, out_features, kernel_size=kernel, stride=kernel, padding=0
            )
        elif scale < 1.0:
            stride = int(round(1.0 / scale))
            self.resample = nn.Conv2d(
                out_features, out_features, kernel_size=3, stride=stride, padding=1
            )
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, self.patch_h, self.patch_w)
        x = self.proj(x)
        return self.resample(x)


# ---------------------------------------------------------------------------
# Feature Fusion Block (Refinenet-style), faithfully from DPT blocks.py
# ---------------------------------------------------------------------------


class _ResidualConvUnit(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.relu = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    """
    Feature fusion block from DPT (FeatureFusionBlock_custom, no BN).

    Optionally adds a second input via resConfUnit1, then applies resConfUnit2,
    bilinearly upsamples × 2, and projects with a 1×1 conv.
    """

    def __init__(self, features: int, has_skip: bool = True):
        super().__init__()
        self.rcu1 = _ResidualConvUnit(features) if has_skip else None
        self.rcu2 = _ResidualConvUnit(features)

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        out = x
        if skip is not None:
            out = out + self.rcu1(skip)
        out = self.rcu2(out)
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
        return out


# ---------------------------------------------------------------------------
# DPT model
# ---------------------------------------------------------------------------


class DPT(nn.Module):
    """
    Dense Prediction Transformer (ViT-B/16) for canopy height prediction.

    Encoder: vanilla ViT-B/16 with 12-channel patch embedding (random init).
    Decoder: Reassemble → 3×3 scratch projections → FeatureFusionBlocks → output head.

    With 512×512 input and patch_size=16, the spatial grid is 32×32 (N=1024 patches).
    The four hooks produce feature maps at 128×128, 64×64, 32×32, and 16×16 after
    Reassemble, which the FeatureFusionBlocks progressively merge up to 256×256
    before the output head doubles to 512×512.
    """

    def __init__(self, config: CONFIG):
        super().__init__()
        img_size = config.DATA.IMG_SIZE
        in_channels = config.DATA.NUM_CHANNELS
        patch_h = img_size // _PATCH_SIZE
        patch_w = img_size // _PATCH_SIZE

        self.vit = VisionTransformer(
            img_size=img_size,
            patch_size=_PATCH_SIZE,
            in_channels=in_channels,
            embed_dim=_EMBED_DIM,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            hook_indices=_HOOK_INDICES,
        )

        # Reassemble: 1×1 proj to intermediate channels, then scale 4×, 2×, 1×, 0.5×
        self.reassemble = nn.ModuleList(
            [
                _Reassemble(
                    _EMBED_DIM, _INTERMEDIATE_FEATURES[0], patch_h, patch_w, scale=4.0
                ),
                _Reassemble(
                    _EMBED_DIM, _INTERMEDIATE_FEATURES[1], patch_h, patch_w, scale=2.0
                ),
                _Reassemble(
                    _EMBED_DIM, _INTERMEDIATE_FEATURES[2], patch_h, patch_w, scale=1.0
                ),
                _Reassemble(
                    _EMBED_DIM, _INTERMEDIATE_FEATURES[3], patch_h, patch_w, scale=0.5
                ),
            ]
        )

        # Scratch: project each intermediate scale to _FEATURES channels
        self.layer1_rn = nn.Conv2d(
            _INTERMEDIATE_FEATURES[0], _FEATURES, kernel_size=3, padding=1, bias=False
        )
        self.layer2_rn = nn.Conv2d(
            _INTERMEDIATE_FEATURES[1], _FEATURES, kernel_size=3, padding=1, bias=False
        )
        self.layer3_rn = nn.Conv2d(
            _INTERMEDIATE_FEATURES[2], _FEATURES, kernel_size=3, padding=1, bias=False
        )
        self.layer4_rn = nn.Conv2d(
            _INTERMEDIATE_FEATURES[3], _FEATURES, kernel_size=3, padding=1, bias=False
        )

        # Feature fusion (Refinenet-style), coarse → fine
        self.refinenet4 = FeatureFusionBlock(_FEATURES, has_skip=False)
        self.refinenet3 = FeatureFusionBlock(_FEATURES)
        self.refinenet2 = FeatureFusionBlock(_FEATURES)
        self.refinenet1 = FeatureFusionBlock(_FEATURES)

        # Output head (DPTDepthModel style, non-negative regression)
        self.output_conv = nn.Sequential(
            nn.Conv2d(_FEATURES, _FEATURES // 2, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(_FEATURES // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU(inplace=False),
        )
        nn.init.constant_(
            self.output_conv[-2].bias, 0.1
        )  # Necessary to mitigate dying ReLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, H, W)"""
        hook_feats = self.vit(x)  # 4 × (B, N, embed_dim), shallowest first

        l1 = self.layer1_rn(self.reassemble[0](hook_feats[0]))  # (B, 256, H/4,  W/4 )
        l2 = self.layer2_rn(self.reassemble[1](hook_feats[1]))  # (B, 256, H/8,  W/8 )
        l3 = self.layer3_rn(self.reassemble[2](hook_feats[2]))  # (B, 256, H/16, W/16)
        l4 = self.layer4_rn(self.reassemble[3](hook_feats[3]))  # (B, 256, H/32, W/32)

        path = self.refinenet4(l4)  # H/16 × W/16
        path = self.refinenet3(path, l3)  # H/8  × W/8
        path = self.refinenet2(path, l2)  # H/4  × W/4
        path = self.refinenet1(path, l1)  # H/2  × W/2

        return self.output_conv(path).squeeze(1)  # H × W
