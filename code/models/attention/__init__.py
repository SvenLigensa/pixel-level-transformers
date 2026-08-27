import torch

from code.config import CONFIG

from .CSWin import CSWinAttention
from .Efficient import EfficientAttention
from .FlashAttention import FlashAttention
from .Focal import FocalAttention
from .Full import FullAttention
from .MemoryEfficient import MemoryEfficientAttention
from .ShiftedWindow import WindowAttention
from .SpatialReduction import SpatialReductionAttention
from .Window import InterlacedPoolAttention


def build_attention(config: CONFIG, dim, stage_idx, block_idx):
    """Build attention module based on config."""
    attn_type = config.MODEL.ATTENTION.TYPE
    num_heads = config.MODEL.ENCODER.NUM_HEADS[stage_idx]
    qkv_bias = config.MODEL.ATTENTION.QKV_BIAS
    dropout = config.MODEL.ATTENTION.DROP_RATE

    patch_size = config.MODEL.ENCODER.PATCH_SIZE
    img_size = config.DATA.IMG_SIZE
    input_resolution = img_size // patch_size // (2**stage_idx)

    # TODO: Try out compiled versions: torch.compile(EfficientAttention(...))
    if attn_type == "Full":
        return FullAttention(dim, num_heads, qkv_bias, dropout)
    elif attn_type == "MemoryEfficient":
        return MemoryEfficientAttention(dim, num_heads, qkv_bias, dropout)
    elif attn_type == "FlashAttention":
        return FlashAttention(dim, num_heads, qkv_bias, dropout)
    elif attn_type == "SpatialReduction":
        sr_ratio = config.MODEL.ATTENTION.SRA.REDUCTION_RATIOS[stage_idx]
        return SpatialReductionAttention(dim, num_heads, qkv_bias, dropout, sr_ratio)
    elif attn_type == "Efficient":
        return EfficientAttention(dim, num_heads, qkv_bias)
    elif attn_type == "CSWin":
        split_size = config.MODEL.ATTENTION.CSWIN.SPLIT_SIZE
        return CSWinAttention(
            dim, num_heads, input_resolution, split_size, qkv_bias, dropout
        )
    elif attn_type == "Window":
        window_size = config.MODEL.ATTENTION.WINDOW.SIZE
        shift_size = window_size // 2 if block_idx % 2 == 1 else 0
        return WindowAttention(
            dim, num_heads, window_size, input_resolution, shift_size, qkv_bias, dropout
        )
    elif attn_type == "StaticWindow":
        window_size = config.MODEL.ATTENTION.WINDOW.SIZE
        return InterlacedPoolAttention(dim, num_heads, window_size, qkv_bias, dropout)
    elif attn_type == "Focal":
        window_size = config.MODEL.ATTENTION.FOCAL.WINDOW_SIZE
        expand_size = config.MODEL.ATTENTION.FOCAL.EXPAND_SIZES[stage_idx]
        focal_window = config.MODEL.ATTENTION.FOCAL.FOCAL_WINDOWS[stage_idx]
        focal_level = config.MODEL.ATTENTION.FOCAL.FOCAL_LEVELS[stage_idx]
        return FocalAttention(
            dim,
            num_heads,
            window_size,
            expand_size,
            focal_window,
            focal_level,
            qkv_bias,
            dropout,
        )
    else:
        raise NotImplementedError(f"Attention type '{attn_type}' not implemented")
