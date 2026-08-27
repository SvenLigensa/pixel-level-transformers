# **Residual U-Net** (ResUNet) baseline for canopy height prediction
# Paper (Zhang 2018): https://ieeexplore.ieee.org/abstract/document/8309343
# Referenced by (Tolan 2024): https://www.sciencedirect.com/science/article/pii/S003442572300439X#bb0345

import torch
import torch.nn as nn
import torch.nn.functional as F

from code.config import CONFIG


class Stem(nn.Module):
    """First, simpler encoder layer (without stride)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        out = self.conv1(x)
        out = self.relu(self.bn(out))
        out = self.conv2(out)
        return out + shortcut


class ResidualBlock(nn.Module):
    """Full-preactivation residual block: BN→ReLU→Conv→BN→ReLU→Conv + shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Conv2d(
            in_channels, out_channels, 1, stride=stride, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        out = self.relu(self.bn1(x))
        out = self.conv1(out)
        out = self.relu(self.bn2(out))
        out = self.conv2(out)
        return out + shortcut


class UpBlock(nn.Module):
    """Transposed Conv, concat skip connection, then ResidualBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.block = ResidualBlock(in_channels // 2 + skip_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.block(torch.cat([skip, self.up(x)], dim=1))


class ResUNet(nn.Module):
    """
    Deep Residual U-Net following the 7-level architecture:
    3 encoder + 1 bridge + 3 decoder residual units.
    Full preactivation residual blocks; stride-2 conv (not pooling) for downsampling.
    """

    def __init__(self, config: CONFIG):
        super().__init__()
        in_channels = config.DATA.NUM_CHANNELS

        self.stem = Stem(in_channels, 64)
        self.enc1 = ResidualBlock(64, 128, 2)
        self.enc2 = ResidualBlock(128, 256, 2)
        self.bridge = ResidualBlock(256, 512, 2)
        self.up1 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up3 = UpBlock(128, 64, 64)
        self.outc = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, H, W)"""
        x1 = self.stem(x)
        x2 = self.enc1(x1)
        x3 = self.enc2(x2)
        b = self.bridge(x3)
        x = self.up1(b, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return self.outc(x).squeeze(1)
