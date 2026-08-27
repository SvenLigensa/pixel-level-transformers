import torch
import torch.nn as nn

from code.config import CONFIG
from code.models.transformer_layers import OverlapPatchEmbed, Stage
from code.utils.my_tensor import bchw2bnc, bnc2bchw


class MiT(nn.Module):
    def __init__(self, config: CONFIG):
        super().__init__()
        depths = config.MODEL.ENCODER.DEPTHS
        num_stages = len(depths)

        self.patch_embeds = nn.ModuleList(
            [OverlapPatchEmbed(config, stage_idx) for stage_idx in range(num_stages)]
        )
        self.stages = nn.ModuleList(
            [
                Stage(config, stage_idx, is_encoder=True)
                for stage_idx in range(num_stages)
            ]
        )
        self.norm_layers = nn.ModuleList(
            [
                nn.LayerNorm(config.MODEL.ENCODER.EMBED_DIM * 2**stage_idx)
                for stage_idx in range(num_stages)
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        x.shape: (B, C, H, W)
        features.shape: 4 * (B, N_i, C_i)
        """
        x = bchw2bnc(x)
        features = []
        for idx, stage in enumerate(self.stages):
            x = bnc2bchw(x)
            x = self.patch_embeds[idx](x)
            x = stage(x)
            x = self.norm_layers[idx](x)
            features.append(x)
        return features

    def no_weight_decay(self):
        return {"patch_embeds"}
