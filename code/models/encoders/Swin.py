import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from code.config import CONFIG
from code.models.transformer_layers import PatchEmbed, PatchMerging, Stage


class SwinEncoder(nn.Module):
    def __init__(self, config: CONFIG):
        super().__init__()

        depths = config.MODEL.ENCODER.DEPTHS
        num_stages = len(depths)

        self.patch_embed = PatchEmbed(config)
        self.pos_drop = nn.Dropout(config.MODEL.DROP_RATE)
        self.stages = nn.ModuleList(
            [
                Stage(config, stage_idx, is_encoder=True)
                for stage_idx in range(num_stages)
            ]
        )
        # Patch merging layer on all except last layer
        self.downsample_layers = nn.ModuleList(
            [PatchMerging(config, stage_idx) for stage_idx in range(num_stages - 1)]
        )
        self.norm = nn.LayerNorm(config.MODEL.ENCODER.EMBED_DIM * 2 ** (num_stages - 1))

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        x.shape: (B, C, H, W)
        features.shape: 4 * (B, N_i, C_i)
            -> Highest resolution: First element of features
        """
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        features = []
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx < len(self.downsample_layers):
                features.append(x)
                x = self.downsample_layers[idx](x)
        x = self.norm(x)
        features.append(x)
        return features
