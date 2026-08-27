"""Visualize the first 100 validation patches from the Europe canopy dataset.

Uses the same train/val split as build.py (seed=1234, 5 % val)
so the patches shown here are the exact ones evaluated during training.

Each patch produces one 2-panel PNG:
  left  — Sentinel-2 RGB (B04/B03/B02)
  right — GEDI canopy-height label [m]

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
import torch
from torch.utils.data import DataLoader

from code.data.europe_dataset.dataset import EuropeCanopyDataset, _build_file_list
from code.utils.visualization import sentinel2_rgb

# ── Defaults ──────────────────────────────────────────────────────────────────
DATA_PATH = "/scratch/tmp/sligensa/datasets/europe_canopy"
CSV_DIR = str(Path(__file__).parent)
METADATA = "metadata_no_france.csv"
N_SAMPLES = 200
OUT_DIR = "val_previews"
VAL_SPLIT_SEED = 1234


def build_val_files(data_path: str, metadata: str, csv_dir: str) -> list[str]:
    """Reproduce the val split from build.py exactly."""
    all_files = _build_file_list(data_path, metadata, csv_dir=csv_dir)
    n_val = int(0.05 * len(all_files))
    n_train = len(all_files) - n_val
    generator = torch.Generator().manual_seed(VAL_SPLIT_SEED)
    train_split, val_split = torch.utils.data.random_split(
        range(len(all_files)), [n_train, n_val], generator=generator
    )
    return [all_files[i] for i in val_split.indices]


def plot_patch(image: torch.Tensor, label: torch.Tensor, filename: str, out_path: str):
    rgb = sentinel2_rgb(image, bands=(3, 2, 1))

    gedi = label.numpy().copy()
    gedi[gedi == 0] = np.nan  # mask no-measurement pixels

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

    axes[0].imshow(rgb)
    axes[0].set_title("Sentinel-2 RGB (B04 / B03 / B02)")
    axes[0].axis("off")

    im = axes[1].imshow(gedi, cmap="viridis", vmin=0, vmax=35)
    axes[1].set_title("GEDI Canopy Height [m]")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], shrink=0.75, label="Height (m)")

    fig.suptitle(filename, fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize Europe val patches.")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--csv-dir", default=CSV_DIR)
    parser.add_argument("--metadata", default=METADATA)
    parser.add_argument("--n", type=int, default=N_SAMPLES)
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    val_files = build_val_files(args.data_path, args.metadata, args.csv_dir)
    print(f"Val split: {len(val_files)} patches  (visualizing first {args.n})")

    dataset = EuropeCanopyDataset(val_files, img_size=256, val=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    saved = 0
    for image_b, label_b, (filename,) in loader:
        if saved >= args.n:
            break
        image = image_b[0]
        label = label_b[0]
        out_path = os.path.join(args.out_dir, Path(filename).stem + ".png")
        plot_patch(image, label, filename, out_path)
        print(f"  [{saved + 1:3d}] {filename}")
        saved += 1

    print(f"\nDone — {saved} previews written to {args.out_dir}/")


if __name__ == "__main__":
    main()
