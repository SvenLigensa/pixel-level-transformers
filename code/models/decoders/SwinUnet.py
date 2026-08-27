import math

import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from code.config import CONFIG
from code.models.transformer_layers import PatchExpand, Stage
from code.utils.my_tensor import bnc2bchw


class SwinDecoder(nn.Module):
    def __init__(self, config: CONFIG):
        super().__init__()

        dim = config.MODEL.ENCODER.EMBED_DIM
        # The decoder has one stage less than the encoder,
        # as in the first one, we only perform PatchExpanding
        self.num_stages = len(config.MODEL.DECODER.SWINUNET.DEPTHS)

        # The first entry of every module list is the
        self.upsample_layers = nn.ModuleList(
            [PatchExpand(config, stage_idx + 1) for stage_idx in range(self.num_stages)]
        )
        self.concat_features = nn.ModuleList(
            [
                nn.Linear(2 * int(dim * 2**stage_idx), int(dim * 2**stage_idx))
                for stage_idx in range(self.num_stages)
            ]
        )
        self.stages = nn.ModuleList(
            [
                Stage(config, stage_idx, is_encoder=False)
                for stage_idx in range(self.num_stages)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        # Upsampling to original resolution
        self.num_upsample_layers = int(math.log2(config.MODEL.ENCODER.PATCH_SIZE))
        self.final_upsample_layers = nn.ModuleList(
            [
                PatchExpand(config, -stage_idx)
                for stage_idx in range(0, self.num_upsample_layers)
            ]
        )
        final_dim = dim // (2**self.num_upsample_layers)
        self.final_conv = nn.Conv2d(final_dim, 1, 1, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """
        x.shape: 4 * (B, N_i, C_i)
        y.shape: (B, H, W)
        """
        _x = x[-1]
        for idx in reversed(range(self.num_stages)):
            _x = self.upsample_layers[idx](_x)
            _x = torch.cat([_x, x[idx]], -1)
            _x = self.concat_features[idx](_x)
            _x = self.stages[idx](_x)
        _x = self.norm(_x)
        # Upsample back to original resolution
        for upsample in self.final_upsample_layers:
            _x = upsample(_x)
        # Final projection to scalar per pixel
        _x = bnc2bchw(_x)
        _x = self.final_conv(_x)
        y = _x.squeeze(1)
        return y
