# Depth Anything V2 baseline for canopy height prediction.
# Yang et al. (2024) "Depth Anything V2."
# Code reference: https://github.com/DepthAnything/Depth-Anything-V2
#
# Encoder: vanilla ViT-B equivalent with 12-channel Sentinel-2 patch embedding (random init).
#   DINOv2's patch_size=14 is replaced with patch_size=16 so that 512 is evenly divisible.
#   Intermediate layer indices [2, 5, 8, 11] match the vitb configuration.
# Decoder: DPTHead — per-scale 1×1 projections, resize to a feature pyramid,
#   FeatureFusionBlock refinement, and a two-stage output conv.
#   Resize layers use ConvTranspose2d for upsampling, matching the original implementation.

import torch
import torch.nn as nn
import torch.nn.functional as F

from code.config import CONFIG

from ._vit_backbone import VisionTransformer

_HOOK_INDICES = [2, 5, 8, 11]
_PATCH_SIZE = 16  # 14 in original DINOv2; changed to 16 for 512×512 divisibility
_EMBED_DIM = 768
_FEATURES = 256
_OUT_CHANNELS = [256, 512, 1024, 1024]


# ---------------------------------------------------------------------------
# Feature Fusion Block — Depth Anything V2 variant with optional target size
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
    Feature fusion block from Depth Anything V2 (util/blocks.py).

    Supports an explicit target `size` for the upsampling step (bilinear, parameter-free),
    falling back to scale_factor=2 when size is not given.
    """

    def __init__(self, features: int, has_skip: bool = True):
        super().__init__()
        self.rcu1 = _ResidualConvUnit(features) if has_skip else None
        self.rcu2 = _ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor = None,
        size: tuple[int, int] = None,
    ) -> torch.Tensor:
        out = x
        if skip is not None:
            out = out + self.rcu1(skip)
        out = self.rcu2(out)
        if size is not None:
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)
        else:
            out = F.interpolate(
                out, scale_factor=2, mode="bilinear", align_corners=True
            )
        return self.out_conv(out)


# ---------------------------------------------------------------------------
# DPT Head (Depth Anything V2 variant)
# ---------------------------------------------------------------------------


class DPTHead(nn.Module):
    """
    DPT decoder head from Depth Anything V2.

    Projects multi-scale ViT features to different channel counts, resizes them
    to a feature pyramid via ConvTranspose2d (matching the original implementation),
    then applies Refinenet-style fusion and two output conv stages.
    """

    def __init__(self, in_channels: int, features: int, out_channels: list[int]):
        super().__init__()

        # Per-scale 1×1 projections: embed_dim → out_channels[i]
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels, c, kernel_size=1) for c in out_channels]
        )

        # Resize layers: 4×up, 2×up, identity, 2×down
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
        ])

        # Scratch: project each scale to `features` channels
        self.layer1_rn = nn.Conv2d(
            out_channels[0], features, kernel_size=3, padding=1, bias=False
        )
        self.layer2_rn = nn.Conv2d(
            out_channels[1], features, kernel_size=3, padding=1, bias=False
        )
        self.layer3_rn = nn.Conv2d(
            out_channels[2], features, kernel_size=3, padding=1, bias=False
        )
        self.layer4_rn = nn.Conv2d(
            out_channels[3], features, kernel_size=3, padding=1, bias=False
        )

        # Refinenet fusion
        self.refinenet4 = FeatureFusionBlock(features, has_skip=False)
        self.refinenet3 = FeatureFusionBlock(features)
        self.refinenet2 = FeatureFusionBlock(features)
        self.refinenet1 = FeatureFusionBlock(features)

        # Two-stage output head
        self.output_conv1 = nn.Conv2d(features, features // 2, kernel_size=3, padding=1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        out_features: list[torch.Tensor],
        patch_h: int,
        patch_w: int,
        target_h: int,
        target_w: int,
    ) -> torch.Tensor:
        """
        out_features: 4 × (B, N, embed_dim), shallowest block first
        returns: (B, 1, target_h, target_w)
        """
        resized = []
        for i, x in enumerate(out_features):
            B, N, C = x.shape
            x = x.permute(0, 2, 1).reshape(B, C, patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            resized.append(x)

        l1, l2, l3, l4 = resized

        l1_rn = self.layer1_rn(l1)  # (B, features, ph*4, pw*4)
        l2_rn = self.layer2_rn(l2)  # (B, features, ph*2, pw*2)
        l3_rn = self.layer3_rn(l3)  # (B, features, ph,   pw  )
        l4_rn = self.layer4_rn(l4)  # (B, features, ph/2, pw/2)

        path = self.refinenet4(l4_rn, size=l3_rn.shape[2:])
        path = self.refinenet3(path, l3_rn, size=l2_rn.shape[2:])
        path = self.refinenet2(path, l2_rn, size=l1_rn.shape[2:])
        path = self.refinenet1(path, l1_rn)  # (B, features, ph*8, pw*8)

        out = self.output_conv1(path)
        out = F.interpolate(
            out, size=(target_h, target_w), mode="bilinear", align_corners=True
        )
        return self.output_conv2(out)


# ---------------------------------------------------------------------------
# Depth Anything V2 model
# ---------------------------------------------------------------------------


class DepthAnythingV2(nn.Module):
    """
    Depth Anything V2 (ViT-B equivalent) for canopy height prediction.

    Encoder: vanilla ViT-B with 12-channel Sentinel-2 patch embedding (random init).
    Decoder: DPTHead with ConvTranspose2d upsampling in the resize layers.

    With 512×512 input and patch_size=16, the spatial grid is 32×32.
    The DPTHead produces a four-scale pyramid at 128×128, 64×64, 32×32, 16×16 which
    is fused up to 256×256 before the output head interpolates to the original 512×512.
    """

    def __init__(self, config: CONFIG):
        super().__init__()
        img_size = config.DATA.IMG_SIZE
        in_channels = config.DATA.NUM_CHANNELS

        self.patch_size = _PATCH_SIZE

        self.vit = VisionTransformer(
            img_size=img_size,
            patch_size=_PATCH_SIZE,
            in_channels=in_channels,
            embed_dim=_EMBED_DIM,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            hook_indices=_HOOK_INDICES,
            drop_path_rate=0.1,  # DINOv2 ViT-B default
        )

        self.depth_head = DPTHead(
            in_channels=_EMBED_DIM,
            features=_FEATURES,
            out_channels=_OUT_CHANNELS,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, H, W)"""
        B, C, H, W = x.shape
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size

        features = self.vit(x)  # 4 × (B, N, embed_dim)
        depth = self.depth_head(features, patch_h, patch_w, H, W)
        return depth.squeeze(1)
