import torch.nn as nn
import torch.nn.functional as F

from code.config import CONFIG
from code.models.decoders import *
from code.models.encoders import *
from code.utils.my_logging import get_logger


def build_model(config: CONFIG):
    logger = get_logger()
    encoder_type = config.MODEL.ENCODER.TYPE.upper()
    decoder_type = config.MODEL.DECODER.TYPE.upper()

    if encoder_type == "BASELINE":
        from code.models.baselines.build import build_baseline_model

        model = build_baseline_model(config, decoder_type)
        logger.info(f"Instantiated baseline model: {model.encoder.__class__.__name__}")
        return model

    if encoder_type == "SWIN":
        encoder = SwinEncoder(config)
    elif encoder_type == "MIT":
        encoder = MiT(config)
    elif encoder_type == "HRFORMER":
        encoder = HRFormer(config)
    else:
        raise ValueError(f"Got unsupported model encoder: '{encoder_type}'")

    if decoder_type == "SWIN":
        decoder = SwinDecoder(config)
    elif decoder_type == "SEGFORMER":
        decoder = MLPHead(config)
    elif decoder_type == "UMIXFORMER":
        decoder = UMixFormerHead(config)
    else:
        raise ValueError(f"Got unsupported model decoder: '{decoder_type}'")

    model = EncoderDecoder(encoder, decoder)
    logger.info(
        f"Instantiated model: {encoder.__class__.__name__}, {decoder.__class__.__name__}"
    )
    return model


class EncoderDecoder(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

        self.logged_warning = False

    def forward(self, x):
        """(B, C, H, W) -> (B, H, W)"""
        _, _, H, W = x.shape
        features = self.encoder(x)
        out = self.decoder(features)
        _, H_out, W_out = out.shape

        if (H_out, W_out) != (H, W):
            if not self.logged_warning:
                logger = get_logger()
                logger.warning(
                    f"Upsampling (bilinear) from ({H_out}, {W_out}) to ({H}, {W})"
                )
                self.logged_warning = True
            out = out.unsqueeze(1)
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
            out = out.squeeze(1)

        return out
