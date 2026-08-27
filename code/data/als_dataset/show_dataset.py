"""Visualize N samples from the preprocessed OpenCanopy dataset.

Produces a single grid figure with one row per sample and three columns:
  1) Sentinel-2 true colour  (B04/B03/B02)
  2) GEDI canopy-height label [m]  (dilated for visibility)
  3) ALS canopy height [m]

Usage:
    uv run python code/data/als_dataset/show_dataset.py
    uv run python code/data/als_dataset/show_dataset.py --data-path /path/to/patches --n 8 --out out.png
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from code.data.als_dataset.dataset import OpenCanopyDataset
from code.utils.visualization import dilate_labels, sentinel2_rgb

# ── Defaults ─────────────────────────────────────────────────────────────────
DATA_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"
N_SAMPLES = 6
OUT_PATH = "sample_overview.png"
HEIGHT_VMIN, HEIGHT_VMAX = 0.0, 35.0  # metres


def main():
    parser = argparse.ArgumentParser(description="Preview OpenCanopy patches.")
    parser.add_argument("--data-path", type=str, default=DATA_PATH)
    parser.add_argument(
        "--n", type=int, default=N_SAMPLES, help="Number of samples to visualize"
    )
    parser.add_argument("--out", type=str, default=OUT_PATH, help="Output PNG path")
    args = parser.parse_args()

    dataset = OpenCanopyDataset(
        data_path=args.data_path,
        img_size=256,
        val=True,
        include_als=True,
    )
    n = min(args.n, len(dataset))
    print(f"Dataset: {len(dataset)} patches in {args.data_path}")
    print(f"Visualizing {n} samples → {args.out}\n")

    n_cols = 3
    fig, axes = plt.subplots(
        n, n_cols, figsize=(n_cols * 4, n * 4), constrained_layout=True
    )
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = [
        "S-2 True Colour (B04/B03/B02)",
        "GEDI Canopy Height [m]",
        "ALS Canopy Height [m]",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10)

    for row in range(n):
        image, label, als, filename = dataset[row]

        axes[row, 0].imshow(sentinel2_rgb(image, bands=(3, 2, 1)))

        # ── GEDI: cm → m, mask no-measurement pixels (0), dilate ─────────
        gedi_m = label.numpy() / 100.0
        gedi_m[gedi_m <= 0] = np.nan
        gedi_m = dilate_labels(gedi_m, size=5)
        im_gedi = axes[row, 1].imshow(
            gedi_m, cmap="viridis", vmin=HEIGHT_VMIN, vmax=HEIGHT_VMAX
        )
        fig.colorbar(im_gedi, ax=axes[row, 1], shrink=0.75, label="m")

        # ── ALS: dm → m ───────────────────────────────────────────────────
        als_m = als.numpy() / 10.0
        als_m[als_m <= 0] = np.nan
        im_als = axes[row, 2].imshow(
            als_m, cmap="viridis", vmin=HEIGHT_VMIN, vmax=HEIGHT_VMAX
        )
        fig.colorbar(im_als, ax=axes[row, 2], shrink=0.75, label="m")

        axes[row, 0].set_ylabel(
            filename, fontsize=7, rotation=0, labelpad=140, va="center"
        )

        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
