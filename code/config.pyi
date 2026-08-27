# config.pyi — static type stub for autocompletion

class DATA:
    BATCH_SIZE: int
    DATASET: str
    DATA_PATH: str
    IMG_SIZE: int
    NUM_CHANNELS: int
    NUM_SAMPLES: int
    PIN_MEMORY: bool
    NUM_WORKERS: int
    VISUALIZE_FILES: list[str]

class MODEL_ENCODER_HRFORMER:
    MODULES_PER_STAGE: list[int]
    BLOCKS_PER_MODULE: int

class MODEL_ENCODER:
    TYPE: str
    PATCH_SIZE: int
    EMBED_DIM: int
    DEPTHS: list[int]
    NUM_HEADS: list[int]
    USE_DWCONV: bool
    HRFORMER: MODEL_ENCODER_HRFORMER

class MODEL_DECODER_SWINUNET:
    DEPTHS: list[int]

class MODEL_DECODER_SEGFORMER:
    EMBED_DIM: int

class MODEL_DECODER_UMIXFORMER:
    EMBED_DIM: int
    NUM_HEADS: list[int]
    PRE_NORM: bool
    EFFICIENT: bool

class MODEL_DECODER:
    TYPE: str
    USE_DWCONV: bool
    SWINUNET: MODEL_DECODER_SWINUNET
    SEGFORMER: MODEL_DECODER_SEGFORMER
    UMIXFORMER: MODEL_DECODER_UMIXFORMER

class MODEL_ATTENTION_WINDOW:
    SIZE: int

class MODEL_ATTENTION_CSWIN:
    SPLIT_SIZE: int

class MODEL_ATTENTION_FOCAL:
    WINDOW_SIZE: int
    FOCAL_LEVELS: list[int]
    FOCAL_WINDOWS: list[int]
    EXPAND_SIZES: list[int]

class MODEL_ATTENTION_SRA:
    REDUCTION_RATIOS: list[int]

class MODEL_ATTENTION:
    TYPE: str
    QKV_BIAS: bool
    DROP_RATE: float
    WINDOW: MODEL_ATTENTION_WINDOW
    CSWIN: MODEL_ATTENTION_CSWIN
    FOCAL: MODEL_ATTENTION_FOCAL
    SRA: MODEL_ATTENTION_SRA

class MODEL:
    NAME: str
    RESUME: str
    DROP_RATE: float
    DROP_PATH_RATE: float
    MLP_RATIO: float
    ENCODER: MODEL_ENCODER
    DECODER: MODEL_DECODER
    ATTENTION: MODEL_ATTENTION

class TRAIN_LR_SCHEDULER:
    NAME: str
    WARMUP_IMAGES: int

class TRAIN_OPTIMIZER:
    NAME: str
    EPS: float
    BETAS: tuple[float, float]

class TRAIN:
    SAMPLES_SEEN: int
    EPOCHS: int
    WEIGHT_DECAY: float
    BASE_LR: float
    WARMUP_LR: float
    MIN_LR: float
    CLIP_GRAD: float
    AUTO_RESUME: bool
    USE_CHECKPOINT: int
    LR_SCHEDULER: TRAIN_LR_SCHEDULER
    OPTIMIZER: TRAIN_OPTIMIZER

class CONFIG:
    BASE: list[str]
    DATA: DATA
    MODEL: MODEL
    TRAIN: TRAIN
    OUTPUT: str
    TAG: str
    PRINT_FREQ: int
    SAVE_FREQ: int
    SEED: int
    EVAL_MODE: bool
    DEBUG_MODE: bool
    LOCAL_RANK: int
