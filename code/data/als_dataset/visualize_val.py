"""Visualize random patches from the OpenCanopy (ALS) dataset.

Each patch produces one 3-panel PNG:
  left   — Sentinel-2 RGB (B04/B03/B02)
  center — GEDI canopy-height label [m]  (stored in cm, converted here)
  right  — ALS canopy-height label [m]   (stored in dm, converted here)

Usage:
    python visualize_val.py [--data-path PATH] [--n 100] [--out-dir val_previews]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[3]))

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from code.data.als_dataset.dataset import OpenCanopyDataset
from code.utils.visualization import dilate_labels, sentinel2_rgb

# ── Defaults ──────────────────────────────────────────────────────────────────
DATA_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"
N_SAMPLES = 100
OUT_DIR = "val_previews"
HEIGHT_MAX = 30


def plot_patch(
    image,
    gedi,
    als,
    filename: str,
    out_path: str,
):
    rgb = sentinel2_rgb(image, bands=(3, 2, 1))

    # cm → m, dm → m; mask no-measurement pixels
    gedi_m = gedi.numpy().copy() / 100.0
    gedi_m[gedi_m == 0] = np.nan

    als_m = als.numpy().copy() / 10.0
    als_m[als_m == 0] = np.nan

    gedi_dilated = dilate_labels(gedi_m, size=5)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    axes[0].imshow(rgb)
    axes[0].set_title("Sentinel-2 RGB (B04 / B03 / B02)")
    axes[0].axis("off")

    im_gedi = axes[1].imshow(gedi_dilated, cmap="viridis", vmin=0, vmax=HEIGHT_MAX)
    axes[1].set_title("GEDI Canopy Height [m]")
    axes[1].axis("off")
    fig.colorbar(im_gedi, ax=axes[1], shrink=0.75, label="Height (m)")

    im_als = axes[2].imshow(als_m, cmap="viridis", vmin=0, vmax=HEIGHT_MAX)
    axes[2].set_title("ALS Canopy Height [m]")
    axes[2].axis("off")
    fig.colorbar(im_als, ax=axes[2], shrink=0.75, label="Height (m)")

    fig.suptitle(filename, fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize OpenCanopy (ALS) patches.")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--n", type=int, default=N_SAMPLES)
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    dataset = OpenCanopyDataset(
        args.data_path,
        img_size=512,
        val=True,
        include_als=True,
    )
    print(f"Dataset: {len(dataset)} patches  (visualizing {min(args.n, len(dataset))})")

    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)

    saved = 0
    for image_b, gedi_b, als_b, (filename,) in loader:
        if saved >= args.n:
            break
        out_path = os.path.join(args.out_dir, Path(filename).stem + ".png")
        plot_patch(image_b[0], gedi_b[0], als_b[0], filename, out_path)
        print(f"  [{saved + 1:3d}] {filename}")
        saved += 1

    print(f"\nDone — {saved} previews written to {args.out_dir}/")


if __name__ == "__main__":
    main()
