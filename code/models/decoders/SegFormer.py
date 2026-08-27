import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import to_2tuple

from code.config import CONFIG
from code.utils.my_tensor import bnc2bchw


class MLPHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """

    def __init__(self, config: CONFIG):
        super().__init__()

        self.num_stages = len(config.MODEL.ENCODER.DEPTHS)
        dim = config.MODEL.DECODER.SEGFORMER.EMBED_DIM
        in_channels = [
            2**i * config.MODEL.ENCODER.EMBED_DIM
            for i in reversed(range(self.num_stages))
        ]
        self.patch_resolution = config.DATA.IMG_SIZE // config.MODEL.ENCODER.PATCH_SIZE

        # Linear projections for each scale
        self.blocks = nn.ModuleList([nn.Linear(in_ch, dim) for in_ch in in_channels])

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(
                in_channels=len(in_channels) * dim,
                out_channels=dim,
                kernel_size=1,
            ),
            nn.SyncBatchNorm(dim),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout2d(config.MODEL.DROP_RATE)
        self.linear_pred = nn.Conv2d(in_channels=dim, out_channels=1, kernel_size=1)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """
        x.shape: 4 * (B, N_i, C_i)
        y.shape: (B, H, W)
        """
        H_out, W_out = to_2tuple(self.patch_resolution)

        # Transform and upsample all stages to highest resolution
        upsampled_features = []
        for idx in range(self.num_stages):
            _x = self.blocks[idx](x[-idx - 1])
            _x = bnc2bchw(_x)
            if _x.shape[2:] != (H_out, W_out):
                _x = F.interpolate(
                    _x, size=(H_out, W_out), mode="bilinear", align_corners=False
                )
            upsampled_features.append(_x)

        # Fuse features
        _c = self.linear_fuse(torch.cat(upsampled_features, dim=1))

        x = self.dropout(_c)
        x = self.linear_pred(x)
        y = x.squeeze(1)
        return y
