# **Xception** baseline for canopy height prediction
# Paper (Lang 2019): https://arxiv.org/abs/1904.13270
# Paper (Lang 2023): https://www.nature.com/articles/s41559-023-02206-6
# Reference Implementation: https://github.com/langnico/global-canopy-height-model/tree/main
#
# Fully convolutional — no spatial downsampling — so output spatial dims equal input dims.
# Geo-prior (lat/lon) and uncertainty branches from the original are omitted.

import torch
import torch.nn as nn

from code.config import CONFIG


def _conv1x1(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class PointwiseBlock(nn.Module):
    """Entry block: three 1x1 convolutions with BN + ReLU and a residual shortcut."""

    def __init__(self, in_channels: int, filters: list[int]):
        super().__init__()
        self.conv1 = _conv1x1(in_channels, filters[0])
        self.bn1 = nn.BatchNorm2d(filters[0])
        self.conv2 = _conv1x1(filters[0], filters[1])
        self.bn2 = nn.BatchNorm2d(filters[1])
        self.conv3 = _conv1x1(filters[1], filters[2])
        self.bn3 = nn.BatchNorm2d(filters[2])
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential(
            _conv1x1(in_channels, filters[-1]),
            nn.BatchNorm2d(filters[-1]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + shortcut)


class SepConvBlock(nn.Module):
    """Residual block with two depthwise-separable convolutions (identity shortcut)."""

    def __init__(self, channels: int):
        super().__init__()
        self.relu = nn.ReLU(inplace=False)
        self.sepconv1 = SeparableConv2d(channels, channels)
        self.bn1 = nn.BatchNorm2d(channels)
        self.sepconv2 = SeparableConv2d(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.sepconv1(self.relu(x))
        out = self.sepconv2(self.relu(self.bn1(out)))
        return self.bn2(out) + x


class XceptionS2(nn.Module):
    """
    XceptionS2 adapted for canopy height prediction, matching Lang et al. (2023) Fig. 3.

    Architecture:
      - Entry block: 3x pointwise conv lifting channels to model_dim (F = 128, 256, model_dim)
      - num_blocks x identical SepConv residual blocks (identity skip within each)
      - With long skip connection
      - 1x1 output conv → single height value per pixel
    """

    def __init__(self, config: CONFIG, model_dim: int = 512, num_blocks: int = 18):
        super().__init__()
        in_channels = config.DATA.NUM_CHANNELS

        self.entry_block = PointwiseBlock(in_channels, [128, 256, model_dim])
        self.sepconv_blocks = nn.Sequential(
            *[SepConvBlock(model_dim) for _ in range(num_blocks)]
        )
        self.out_conv = _conv1x1(model_dim, 1)
        self._manual_init()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, H, W)"""
        x = self.entry_block(x)
        shortcut = x  # long skip connection
        x = self.sepconv_blocks(x)
        x = x + shortcut
        return self.out_conv(x).squeeze(1)

    def _manual_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
