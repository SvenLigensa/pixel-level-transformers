import os

import torch

from code.config import CONFIG

from .my_logging import get_logger


def save_checkpoint(config: CONFIG, model, optimizer, lr_scheduler, epoch: int, samples_seen: int):
    logger = get_logger()
    save_state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "epoch": epoch,
        "samples_seen": samples_seen,
        "config": config,
    }
    save_path = os.path.join(config.OUTPUT, f"ckpt_epoch{epoch}.pth")
    torch.save(save_state, save_path)
    logger.info(f"Model saved at '{save_path}'")


def load_checkpoint(config: CONFIG, model, optimizer, lr_scheduler):
    logger = get_logger()
    logger.info(f"Resuming from {config.MODEL.RESUME}")
    checkpoint = torch.load(config.MODEL.RESUME, map_location="cpu", weights_only=False)
    msg = model.load_state_dict(checkpoint["model"], strict=False)
    if msg.missing_keys or msg.unexpected_keys:
        logger.warning(f"Missing keys: {msg.missing_keys}")
        logger.warning(f"Unexpected keys: {msg.unexpected_keys}")

    if (
        not config.EVAL_MODE
        and "optimizer" in checkpoint
        and "lr_scheduler" in checkpoint
    ):
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        config.defrost()
        if "epoch" in checkpoint:
            config.TRAIN.START_EPOCH = checkpoint["epoch"] + 1
            if "samples_seen" in checkpoint:
                config.TRAIN.SAMPLES_SEEN = checkpoint["samples_seen"]
            logger.info(
                f"Successfully loaded '{config.MODEL.RESUME}' (Resuming from epoch {checkpoint['epoch'] + 1}, samples seen: {checkpoint.get('samples_seen', 'unknown')})"
            )
        elif "samples_seen" in checkpoint:
            config.TRAIN.SAMPLES_SEEN = checkpoint["samples_seen"]
            config.TRAIN.START_EPOCH = checkpoint["samples_seen"] // config.DATA.NUM_SAMPLES
            logger.info(
                f"Successfully loaded '{config.MODEL.RESUME}' (Samples seen: {checkpoint['samples_seen']})"
            )
        config.freeze()

    del checkpoint
    torch.cuda.empty_cache()


def auto_resume_helper(output_dir: str) -> str:
    logger = get_logger()
    checkpoints = os.listdir(output_dir)
    checkpoints = [ckpt for ckpt in checkpoints if ckpt.endswith(".pth")]
    logger.info(f"Checkpoints found in '{output_dir}': {checkpoints}")
    if len(checkpoints) > 0:
        latest_checkpoint = max(
            [os.path.join(output_dir, d) for d in checkpoints], key=os.path.getmtime
        )
        logger.info(f"Using latest checkpoint: {latest_checkpoint}")
        resume_file = latest_checkpoint
    else:
        resume_file = ""
    return resume_file
