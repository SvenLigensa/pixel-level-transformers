"""Dataset for the preprocessed OpenCanopy patches.

Loads NPZ patches produced by preprocess.py. Each patch must contain all three
arrays (complete triples):
    sentinel2:  (12, H, H) float32, scaled to [0, 1]
    gedi:       (H, H)     float32, canopy height in cm
    als:        (H, H)     float32, ALS height in dm

Returns (image_tensor, label_tensor) or (image_tensor, label_tensor, filename)
depending on the val flag.
"""

import os
from glob import glob

import numpy as np
import torch
from torch.utils.data import Dataset


class OpenCanopyDataset(Dataset):
    """Reads pre-tiled NPZ patches from the OpenCanopy dataset.

    Only patches containing sentinel2, gedi, AND als arrays are loaded.

    Parameters
    ----------
    data_path : str
        Directory containing the *.npz patches (output of preprocess.py).
    img_size : int
        Spatial crop size. If smaller than the native patch size, a center-crop is applied.
    num_samples : int | None
        Optionally limit the number of patches (useful for quick debugging).
    val : bool
        If True, __getitem__ also returns the filename.
    include_als : bool
        If True, __getitem__ returns the ALS height map as a fourth element.
    """

    def __init__(
        self,
        data_path: str,
        img_size: int = 256,
        num_samples: int | None = None,
        val: bool = False,
        include_als: bool = False,
    ):
        self.val = val
        self.img_size = img_size
        self.include_als = include_als

        all_files = sorted(glob(os.path.join(data_path, "*.npz")))
        if num_samples is not None:
            all_files = all_files[:num_samples]

        self.files = [f for f in all_files if "als" in np.load(f).files]

        if len(self.files) == 0:
            raise FileNotFoundError(
                f"No complete .npz triples (sentinel2 + gedi + als) found in {data_path}. "
                "Did you run preprocess.py first?"
            )

    @property
    def filenames(self) -> list[str]:
        """Basenames of all patches in the dataset."""
        return [os.path.basename(f) for f in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        data = np.load(path)

        image_tensor = torch.from_numpy(data["sentinel2"].astype(np.float32))
        label_tensor = torch.from_numpy(data["gedi"].astype(np.float32))
        als_tensor = (
            torch.from_numpy(data["als"].astype(np.float32))
            if self.include_als
            else None
        )

        native_size = image_tensor.shape[-1]
        if self.img_size < native_size:
            s = (native_size - self.img_size) // 2
            image_tensor = image_tensor[:, s : s + self.img_size, s : s + self.img_size]
            label_tensor = label_tensor[s : s + self.img_size, s : s + self.img_size]
            if als_tensor is not None:
                als_tensor = als_tensor[s : s + self.img_size, s : s + self.img_size]

        if self.include_als:
            if self.val:
                return image_tensor, label_tensor, als_tensor, os.path.basename(path)
            return image_tensor, label_tensor, als_tensor

        if self.val:
            return image_tensor, label_tensor, os.path.basename(path)
        return image_tensor, label_tensor
