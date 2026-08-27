import torch.nn as nn
import torch.nn.functional as F

from code.config import CONFIG
from .DepthAnythingV2 import DepthAnythingV2
from .DPT import DPT
from .ResUNet import ResUNet
from .UNet import UNet
from .Xception import XceptionS2

_BASELINES: dict[str, type[nn.Module]] = {
    "XCEPTION": XceptionS2,
    "UNET": UNet,
    "RESUNET": ResUNet,
    "DPT": DPT,
    "DEPTH_ANYTHING_V2": DepthAnythingV2,
}


class BaselineWrapper(nn.Module):
    """
    Wraps a standalone baseline model to expose `.encoder` and `.decoder` attributes
    expected by the training framework for parameter counting.

    `.encoder` holds all model parameters; `.decoder` is a parameter-free Identity.
    Bilinear upsampling is applied if the model output is smaller than the input.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.encoder = model
        self.decoder = nn.Identity()

    def forward(self, x):
        """(B, C, H, W) -> (B, H, W)"""
        _, _, H, W = x.shape
        out = self.encoder(x)
        if out.shape[-2:] != (H, W):
            out = out.unsqueeze(1)
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
            out = out.squeeze(1)
        return out


def build_baseline_model(config: CONFIG, baseline_type: str) -> BaselineWrapper:
    if baseline_type not in _BASELINES:
        raise ValueError(
            f"Unknown baseline type: '{baseline_type}'. "
            f"Available: {list(_BASELINES.keys())}"
        )
    model = _BASELINES[baseline_type](config)
    return BaselineWrapper(model)
