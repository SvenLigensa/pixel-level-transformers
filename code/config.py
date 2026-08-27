import os
from typing import TypeVar

import yaml
from yacs.config import CfgNode as CN

CONFIG = TypeVar("CONFIG")

_C = CN()

# Base config files
_C.BASE = [""]

# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
_C.DATA.BATCH_SIZE = 1  # Batch size per GPU
_C.DATA.DATASET = ""  # Dataset name (europe-canopy or open-canopy)
_C.DATA.DATA_PATH = ""  # Path to the dataset
_C.DATA.IMG_SIZE = 256  # Input image size
_C.DATA.NUM_CHANNELS = 12  # Number of channels in input
_C.DATA.NUM_SAMPLES = None  # Number of images per epoch (None = use all)
_C.DATA.PIN_MEMORY = True  # Whether to pin CPU memory in training DataLoader
_C.DATA.NUM_WORKERS = 16  # Number of data loading threads
_C.DATA.VISUALIZE_FILES = [""]  # Files to visualize in WandB

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.NAME = "default"  # Model name
_C.MODEL.RESUME = ""  # Checkpoint to resume
_C.MODEL.DROP_RATE = 0.0  # Dropout rate
_C.MODEL.DROP_PATH_RATE = 0.0  # Drop path rate
_C.MODEL.MLP_RATIO = 4
_C.MODEL.LEARNED_UPSAMPLE = False

# ----- Encoder-specific settings -----
_C.MODEL.ENCODER = CN()
_C.MODEL.ENCODER.TYPE = ""  # Which encoder (i.e. backbone) to use
_C.MODEL.ENCODER.PATCH_SIZE = 1
_C.MODEL.ENCODER.EMBED_DIM = 12  # Embedding dimension of the model (first stage)
_C.MODEL.ENCODER.DEPTHS = [0, 0, 0, 0]  # Depths of the four encoder stages
_C.MODEL.ENCODER.NUM_HEADS = [0, 0, 0, 0]
# Whether to use a DW-Conv layer between the Linear layers
_C.MODEL.ENCODER.USE_DWCONV = False

_C.MODEL.ENCODER.HRFORMER = CN()
_C.MODEL.ENCODER.HRFORMER.MODULES_PER_STAGE = [0, 0, 0]  # Default: [1, 4, 2]
_C.MODEL.ENCODER.HRFORMER.BLOCKS_PER_MODULE = 0  # Default: 2

# ----- Decoder-specific settings -----
_C.MODEL.DECODER = CN()
_C.MODEL.DECODER.TYPE = ""  # Which decoder (i.e. head) to use
# Whether to use a DW-Conv layer between the Linear layers
_C.MODEL.DECODER.USE_DWCONV = False

_C.MODEL.DECODER.SWINUNET = CN()
_C.MODEL.DECODER.SWINUNET.DEPTHS = [0, 0, 0]  # Depths of the three decoder stages

_C.MODEL.DECODER.SEGFORMER = CN()
_C.MODEL.DECODER.SEGFORMER.EMBED_DIM = 0

_C.MODEL.DECODER.UMIXFORMER = CN()
_C.MODEL.DECODER.UMIXFORMER.EMBED_DIM = 0
_C.MODEL.DECODER.UMIXFORMER.NUM_HEADS = [0, 0, 0, 0]
_C.MODEL.DECODER.UMIXFORMER.PRE_NORM = False
_C.MODEL.DECODER.UMIXFORMER.EFFICIENT = False
# Cross-attention type for decoder blocks: "Full", "Flash", "Efficient" (linear), "Window" (local windowed).
# Empty string preserves the legacy selection logic for backward compatibility.
_C.MODEL.DECODER.UMIXFORMER.ATTENTION_TYPE = ""

# ----- Attention-specific settings -----
_C.MODEL.ATTENTION = CN()
_C.MODEL.ATTENTION.TYPE = ""  # Which attention mechanism to use
_C.MODEL.ATTENTION.QKV_BIAS = True
_C.MODEL.ATTENTION.DROP_RATE = 0.0  # Dropout rate for attention matrix

_C.MODEL.ATTENTION.WINDOW = CN()
_C.MODEL.ATTENTION.WINDOW.SIZE = 0

_C.MODEL.ATTENTION.CSWIN = CN()
_C.MODEL.ATTENTION.CSWIN.SPLIT_SIZE = 0

_C.MODEL.ATTENTION.FOCAL = CN()
_C.MODEL.ATTENTION.FOCAL.WINDOW_SIZE = 0
_C.MODEL.ATTENTION.FOCAL.FOCAL_LEVELS = [0, 0, 0, 0]  # [1, 1, 1, 1]
_C.MODEL.ATTENTION.FOCAL.FOCAL_WINDOWS = [0, 0, 0, 0]  # [7, 5, 3, 1]
_C.MODEL.ATTENTION.FOCAL.EXPAND_SIZES = [0, 0, 0, 0]  # [3, 3, 3, 3]

_C.MODEL.ATTENTION.SRA = CN()
_C.MODEL.ATTENTION.SRA.REDUCTION_RATIOS = [0, 0, 0, 0]  # [8, 4, 2, 1]

# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.SAMPLES_SEEN = 0
_C.TRAIN.START_EPOCH = 0
_C.TRAIN.EPOCHS = 1  # ~170k images
_C.TRAIN.WEIGHT_DECAY = 0.0  # Weight decay
_C.TRAIN.BASE_LR = 5e-4  # Swin Defaults for LR
_C.TRAIN.WARMUP_LR = 5e-7  # Swin Defaults for LR
_C.TRAIN.MIN_LR = 5e-6  # Swin Defaults for LR
_C.TRAIN.CLIP_GRAD = 5.0  # Clip gradient norm
_C.TRAIN.AUTO_RESUME = True  # Auto resume from latest checkpoint
# Whether to use gradient checkpointing to save memory
# 0=no, 1=block-wise, 2=stage-wise
_C.TRAIN.USE_CHECKPOINT = 1

_C.TRAIN.LR_SCHEDULER = CN()
_C.TRAIN.LR_SCHEDULER.NAME = "cosine"  # LR scheduler
_C.TRAIN.LR_SCHEDULER.WARMUP_IMAGES = (
    10240  # Number of warmup images (1/8 of the dataset)
)

# Same as Swin
_C.TRAIN.OPTIMIZER = CN()
_C.TRAIN.OPTIMIZER.NAME = "adamw"  # Optimizer
_C.TRAIN.OPTIMIZER.EPS = 1e-8
_C.TRAIN.OPTIMIZER.BETAS = (0.9, 0.999)

# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
_C.OUTPUT = "/scratch/tmp/sligensa/efficient-vision-attention"  # Path to output folder
_C.TAG = "_"  # Tag of experiment
_C.PRINT_FREQ = 1024  # Frequency to print logging info (every ~1k images)
_C.SAVE_FREQ = 1  # DEPRECATED!
_C.SEED = 42  # Fixed random seed
_C.EVAL_MODE = False  # Whether to only perform evaluation
_C.DEBUG_MODE = False  # Whether to only perform model debugging
_C.BENCHMARK_MODE = False  # Whether to only perform model benchmarking
# local rank for DistributedDataParallel, given by command line argument
_C.LOCAL_RANK = 0


def _update_config_from_file(config, cfg_file):
    config.defrost()
    with open(cfg_file, "r") as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    for cfg in yaml_cfg.setdefault("BASE", [""]):
        if cfg:
            _update_config_from_file(
                config, os.path.join(os.path.dirname(cfg_file), cfg)
            )
    print("=> Merge config from {}".format(cfg_file))
    config.merge_from_file(cfg_file)
    config.freeze()


def update_config(config, args):
    _update_config_from_file(config, args.cfg)

    config.defrost()
    if args.opts:
        config.merge_from_list(args.opts)

    # merge from specific arguments
    if args.batch_size:
        config.DATA.BATCH_SIZE = args.batch_size
    if args.data_path:
        config.DATA.DATA_PATH = args.data_path
    if args.resume:
        config.MODEL.RESUME = args.resume
    if args.output:
        config.OUTPUT = args.output
    if args.tag:
        config.TAG = args.tag
    if args.eval:
        config.EVAL_MODE = True
    if args.debug:
        config.DEBUG_MODE = True
    if args.benchmark:
        config.BENCHMARK_MODE = True

    # set local rank for distributed training
    config.LOCAL_RANK = args.local_rank
    # output folder
    config.OUTPUT = os.path.join(config.OUTPUT, config.MODEL.NAME, config.TAG)

    config.freeze()


def get_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = _C.clone()
    update_config(config, args)

    return config
