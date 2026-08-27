"""Dataset for the Europe canopy height prediction data.

Loads preprocessed NPZ patches produced by preprocess.py. Each patch contains:
    sentinel2:  (12, 256, 256) float32, per-channel scaled to [0, 1]
    gedi:       (256, 256)     float32, canopy height in m (0 = no measurement)

Samples are discovered via a metadata CSV (e.g. metadata_no_france.csv) which
lists tile names and sample IDs. The train/val split is done in build_loader
via random_split on the file list.
"""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _build_file_list(
    data_path: str, metadata_filename: str, csv_dir: str | None = None
) -> list[str]:
    """Read a metadata CSV and return the list of absolute .npz paths."""
    csv_path = os.path.join(csv_dir or data_path, metadata_filename)
    df = pd.read_csv(csv_path)
    paths = (
        df["tile"].apply(lambda t: os.path.join(data_path, "samples", t, t))
        + "_"
        + df["sample_id"].astype(str)
        + ".npz"
    )
    return paths.tolist()


class EuropeCanopyDataset(Dataset):
    """Multi-temporal Sentinel-2 dataset for Europe canopy height.

    Parameters
    ----------
    files : list[str]
        Absolute paths to .npz patch files.
    img_size : int
        Spatial size. If < 256 a center-crop is applied.
    val : bool
        If True, __getitem__ also returns the filename (for visualization).
    """

    def __init__(
        self,
        files: list[str],
        img_size: int = 256,
        val: bool = False,
    ):
        self.files = files
        self.val = val
        self.img_size = img_size

        if len(self.files) == 0:
            raise FileNotFoundError("EuropeCanopyDataset received an empty file list.")

    @property
    def filenames(self) -> list[str]:
        return [os.path.basename(f) for f in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        data = np.load(path)

        image_tensor = torch.from_numpy(data["sentinel2"].astype(np.float32))
        label_tensor = torch.from_numpy(data["gedi"].astype(np.float32))

        if self.img_size < 256:
            offset = (256 - self.img_size) // 2
            image_tensor = image_tensor[:, offset:-offset, offset:-offset]
            label_tensor = label_tensor[offset:-offset, offset:-offset]

        if self.val:
            return image_tensor, label_tensor, os.path.basename(path)
        return image_tensor, label_tensor
