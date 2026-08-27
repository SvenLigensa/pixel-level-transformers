import matplotlib.cm as cm
import numpy as np
import torch
import torch.distributed as dist

from code.config import CONFIG

CMAP = cm.get_cmap("magma")


def wandb_condition(config: CONFIG) -> bool:
    """Check if Weights & Biases logging should be active."""
    return dist.get_rank() == 0 and not config.DEBUG_MODE and not config.BENCHMARK_MODE


def tensor_to_img(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a torch tensor to a uint8 NumPy image of shape (H, W, 3),
    using fixed normalization [0, 30] if a colormap is applied.

    Args:
        tensor: PyTorch tensor (CHW, HWC, or 2D).
    """
    img = tensor.detach().cpu().float().numpy()

    # Handle tensor shape
    if img.ndim == 3:
        if img.shape[0] == 1:
            img = img[0]
        else:
            img = np.transpose(img, (1, 2, 0))

    nan_mask = ~np.isfinite(img)

    if img.ndim == 2:
        # Fixed normalization: [0, 30]
        vmin, vmax = 0.0, 30.0
        denom = vmax - vmin
        img_norm = np.clip((img - vmin) / (denom + 1e-8), 0, 1)

        cmap_obj = CMAP
        img = cmap_obj(img_norm, bytes=True)[..., :3]

        # Replace NaNs with white
        if nan_mask.any():
            img[nan_mask] = [255, 255, 255]
    else:
        # Rescale from [-1, 1] or [0, 1] to [0, 255]
        if img.min() < 0:
            img = (img + 1) / 2.0
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)

        if nan_mask.any():
            if img.ndim == 3:
                img[nan_mask] = [255, 255, 255]
            else:
                img[nan_mask] = 255

    return img


def create_colorbar(height: int, width: int) -> np.ndarray:
    """
    Generate a colorbar (without using matplotlib plotting),
    fixed to represent range [0, 30].
    """
    gradient = np.linspace(30, 0, height, dtype=np.float32)[:, None]
    gradient = np.repeat(gradient, width, axis=1)

    # Normalize manually to [0, 1]
    gradient_norm = np.clip(gradient / 30.0, 0, 1)

    cmap_obj = CMAP
    return cmap_obj(gradient_norm, bytes=True)[..., :3]
