import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath
from torch.utils.checkpoint import checkpoint

from code.config import CONFIG
from code.models.attention import build_attention
from code.utils.my_tensor import bchw2bnc, bnc2bchw


class Mlp(nn.Module):
    """MLP with dw-conv and batch normalization."""

    def __init__(self, config: CONFIG, stage_idx: int):
        super().__init__()

        dim = int(config.MODEL.ENCODER.EMBED_DIM * 2**stage_idx)
        hidden_dim = dim * config.MODEL.MLP_RATIO

        self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.norm1 = nn.BatchNorm2d(hidden_dim)
        self.act1 = nn.GELU()
        self.dw3x3 = nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_dim,
        )
        self.norm2 = nn.BatchNorm2d(hidden_dim)
        self.act2 = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.norm3 = nn.BatchNorm2d(dim)
        self.act3 = nn.GELU()

        self.drop = (
            nn.Dropout(config.MODEL.DROP_RATE)
            if config.MODEL.DROP_RATE > 0.0
            else nn.Identity()
        )

    def forward(self, x):
        """
        x.shape: (B, N, C)
        out.shape: (B, N, C)
        """
        x = bnc2bchw(x)
        x = self.act1(self.norm1(self.fc1(x)))
        x = self.act2(self.norm2(self.dw3x3(x)))
        x = self.drop(x)
        x = self.act3(self.norm3(self.fc2(x)))
        x = self.drop(x)
        x = bchw2bnc(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: CONFIG, stage_idx: int, block_idx: int, module_idx: int):
        super().__init__()

        dim = config.MODEL.ENCODER.EMBED_DIM * (2**stage_idx)

        # Calculate drop path rate
        total_blocks = sum(
            [
                modules * config.MODEL.ENCODER.HRFORMER.BLOCKS_PER_MODULE
                for modules in config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE
            ]
        )
        dpr = [
            x.item()
            for x in torch.linspace(0, config.MODEL.DROP_PATH_RATE, total_blocks)
        ]

        drop_path = dpr[
            module_idx * config.MODEL.ENCODER.HRFORMER.BLOCKS_PER_MODULE + block_idx
        ]

        self.attn = build_attention(config, dim, stage_idx, block_idx)
        self.norm1 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(config, stage_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, C)
        out.shape: (B, N, C)
        """
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels // 4, kernel_size=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels // 4)
        self.conv2 = nn.Conv2d(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels // 4)
        self.conv3 = nn.Conv2d(
            out_channels // 4, out_channels, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if in_channels != out_channels:
            # Adapt channel dimension of residual connection
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.SyncBatchNorm(out_channels, momentum=0.1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


class TransformerModule(nn.Module):
    """Multi-branch transformer module with feature fusion."""

    def __init__(self, config: CONFIG, stage_idx: int, module_idx: int):
        super().__init__()

        self.stage_idx = stage_idx
        embed_dim = config.MODEL.ENCODER.EMBED_DIM
        self.num_channels = [(2**i) * embed_dim for i in range(stage_idx)]
        num_blocks = config.MODEL.ENCODER.HRFORMER.BLOCKS_PER_MODULE
        self.use_checkpoint = config.TRAIN.USE_CHECKPOINT == 1

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        TransformerBlock(config, stage, block_idx, module_idx)
                        for block_idx in range(num_blocks)
                    ]
                )
                for stage in range(stage_idx)
            ]
        )
        self.fuse_layers = self._make_fuse_layers(self.num_channels)
        self.relu = nn.ReLU(inplace=True)

    def _make_fuse_layers(self, out_channels: list[int]) -> nn.ModuleList | None:
        """Create fusion layers for combining multi-scale features."""
        if self.stage_idx == 1:
            return None

        fuse_layers = []

        for i in range(self.stage_idx):
            fuse_layer = []
            for j in range(self.stage_idx):
                if j > i:  # Upsample
                    fuse_layer.append(
                        self._make_upsample_layer(
                            self.num_channels[j],
                            self.num_channels[i],
                            scale_factor=2 ** (j - i),
                        )
                    )
                elif j == i:  # No change
                    fuse_layer.append(None)
                else:  # Downsample
                    fuse_layer.append(
                        self._make_downsample_layer(
                            self.num_channels[j],
                            self.num_channels[i],
                            num_layers=i - j,
                        )
                    )
            fuse_layers.append(nn.ModuleList(fuse_layer))

        return nn.ModuleList(fuse_layers)

    def _make_upsample_layer(
        self, in_ch: int, out_ch: int, scale_factor: int
    ) -> nn.Sequential:
        """Create upsampling layer."""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.SyncBatchNorm(out_ch, momentum=0.1),
            nn.Upsample(scale_factor=scale_factor, mode="nearest"),
        )

    def _make_downsample_layer(
        self, in_ch: int, out_ch: int, num_layers: int
    ) -> nn.Sequential:
        """Create downsampling layer using depthwise separable convs."""
        layers = []
        for k in range(num_layers):
            is_last = k == num_layers - 1
            out_channels = out_ch if is_last else in_ch

            layers.append(
                nn.Sequential(
                    # Depthwise
                    nn.Conv2d(
                        in_ch,
                        in_ch,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        groups=in_ch,
                        bias=False,
                    ),
                    nn.SyncBatchNorm(in_ch, momentum=0.1),
                    # Pointwise
                    nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False),
                    nn.SyncBatchNorm(out_channels, momentum=0.1),
                    *([] if is_last else [nn.ReLU(inplace=True)]),
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        """Forward pass with multi-scale feature fusion."""
        if self.stage_idx == 1:
            x_bnc = bchw2bnc(x[0])
            out = self.branches[0](x_bnc)
            return [bnc2bchw(out)]

        # Process each branch
        branch_outputs = []
        for i in range(self.stage_idx):
            x_bnc = bchw2bnc(x[i])
            if self.use_checkpoint and self.training:
                branch_out = checkpoint(self.branches[i], x_bnc, use_reentrant=False)
            else:
                branch_out = self.branches[i](x_bnc)
            # Convert back to BCHW
            branch_outputs.append(bnc2bchw(branch_out))

        # Fuse features across scales
        fused_outputs = []
        for i in range(len(self.fuse_layers)):
            y = branch_outputs[i]

            for j in range(self.stage_idx):
                if i == j:
                    continue
                elif self.fuse_layers[i][j] is not None:
                    feature = self.fuse_layers[i][j](branch_outputs[j])

                    if feature.shape[-2:] != y.shape[-2:]:
                        feature = F.interpolate(
                            feature,
                            size=y.shape[-2:],
                            mode="bilinear",
                            align_corners=True,
                        )
                    y = y + feature

            fused_outputs.append(self.relu(y))

        return fused_outputs


class HRFormer(nn.Module):
    """High-Resolution Transformer for dense prediction tasks."""

    def __init__(self, config: CONFIG):
        super().__init__()

        stem_channels = 64
        embed_dim = config.MODEL.ENCODER.EMBED_DIM
        num_stages = len(config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE) + 1
        self.num_channels = [(2**i) * embed_dim for i in range(num_stages)]
        num_blocks_per_module = config.MODEL.ENCODER.HRFORMER.BLOCKS_PER_MODULE

        k = math.log2(config.MODEL.ENCODER.PATCH_SIZE)
        first_stride = 2 ** math.floor((k + 1) / 2)
        second_stride = 2 ** math.floor(k / 2)
        first_stride, second_stride = int(first_stride), int(second_stride)

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(
                config.DATA.NUM_CHANNELS,
                stem_channels,
                kernel_size=3,
                stride=first_stride,
                padding=1,
                bias=False,
            ),
            nn.SyncBatchNorm(stem_channels, momentum=0.1),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                stem_channels,
                stem_channels,
                kernel_size=3,
                stride=second_stride,
                padding=1,
                bias=False,
            ),
            nn.SyncBatchNorm(stem_channels, momentum=0.1),
            nn.ReLU(inplace=True),
        )
        # Stage 1 (Conv-based)
        layers = [
            ConvBlock(in_channels=stem_channels, out_channels=self.num_channels[0])
        ]
        for _ in range(1, num_blocks_per_module):
            layers.append(ConvBlock(self.num_channels[0], self.num_channels[0]))
        self.stage1 = nn.Sequential(*layers)
        # Transitions (Conv-based) from Stage 1->2, 2->3, 3->4
        self.transition1 = self._make_transition(
            [self.num_channels[0]], self.num_channels[:2]
        )
        self.transition2 = self._make_transition(
            self.num_channels[:2], self.num_channels[:3]
        )
        self.transition3 = self._make_transition(
            self.num_channels[:3], self.num_channels
        )
        # Stages 2-4 (Transformer-based)
        self.stage2 = nn.Sequential(
            *[
                TransformerModule(config, stage_idx=2, module_idx=i)
                for i in range(config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE[0])
            ]
        )
        self.stage3 = nn.Sequential(
            *[
                TransformerModule(
                    config,
                    stage_idx=3,
                    module_idx=config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE[0] + i,
                )
                for i in range(config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE[1])
            ]
        )
        self.stage4 = nn.Sequential(
            *[
                TransformerModule(
                    config,
                    stage_idx=4,
                    module_idx=sum(config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE[:2])
                    + i,
                )
                for i in range(config.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE[2])
            ]
        )

    def _make_transition(
        self, in_channels: list[int], out_channels: list[int]
    ) -> nn.ModuleList:
        """Create transition layers between stages."""
        num_in = len(in_channels)
        num_out = len(out_channels)
        transitions = []

        for i in range(num_out):
            if i < num_in:
                if in_channels[i] != out_channels[i]:
                    transitions.append(
                        nn.Sequential(
                            nn.Conv2d(
                                in_channels[i],
                                out_channels[i],
                                kernel_size=3,
                                padding=1,
                                bias=False,
                            ),
                            nn.SyncBatchNorm(out_channels[i], momentum=0.1),
                            nn.ReLU(inplace=True),
                        )
                    )
                else:
                    transitions.append(nn.Identity())
            else:
                # Add new branch with downsampling
                layers = []
                for j in range(i + 1 - num_in):
                    in_ch = in_channels[-1]
                    out_ch = out_channels[i] if j == i - num_in else in_ch
                    layers.append(
                        nn.Sequential(
                            nn.Conv2d(
                                in_ch,
                                out_ch,
                                kernel_size=3,
                                stride=2,
                                padding=1,
                                bias=False,
                            ),
                            nn.SyncBatchNorm(out_ch, momentum=0.1),
                            nn.ReLU(inplace=True),
                        )
                    )
                transitions.append(nn.Sequential(*layers))

        return nn.ModuleList(transitions)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass."""
        x = self.stem(x)
        x = self.stage1(x)

        # Stage 2
        x = [
            trans(x) if not isinstance(trans, nn.Identity) else x
            for trans in self.transition1
        ]
        x = self.stage2(x)

        # Stage 3
        x_list = []
        for i in range(len(self.transition2)):
            if i >= len(x):
                x_list.append(self.transition2[i](x[-1]))
            elif isinstance(self.transition2[i], nn.Identity):
                x_list.append(x[i])
            else:
                x_list.append(self.transition2[i](x[i]))
        x = x_list
        x = self.stage3(x)

        # Stage 4
        x_list = []
        for i in range(len(self.transition3)):
            if i >= len(x):
                x_list.append(self.transition3[i](x[-1]))
            elif isinstance(self.transition3[i], nn.Identity):
                x_list.append(x[i])
            else:
                x_list.append(self.transition3[i](x[i]))
        x = x_list
        x = self.stage4(x)

        x = [bchw2bnc(xi) for xi in x]
        return x
