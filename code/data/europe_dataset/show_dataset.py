"""Visualize samples from the Europe canopy height dataset.

Produces one 2-panel figure per sample:
  1) Sentinel-2 RGB composite (bands B02/B03/B04)
  2) GEDI canopy-height label [m]  (sum of 3 height channels)

Usage:
    python show_dataset.py [--data-path PATH] [--n 5] [--out-dir previews]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[3]))

import matplotlib.pyplot as plt
import numpy as np
from dataset import EuropeCanopyDataset, _build_file_list

from code.utils.visualization import sentinel2_rgb

# ── Defaults ─────────────────────────────────────────────────────────────────
DATA_PATH = "/scratch/tmp/sligensa/datasets/europe_canopy"
CSV_DIR = "/scratch/tmp/sligensa/efficient-vision-attention/code/data/europe_dataset"
METADATA = "metadata_no_france.csv"
N_SAMPLES = 5
OUT_DIR = "previews"


def plot_sample(
    image: torch.Tensor,
    label: torch.Tensor,
    filename: str,
    out_dir: str,
):
    rgb = sentinel2_rgb(image, bands=(3, 2, 1))

    gedi_m = label.numpy()
    gedi_m[gedi_m == 0] = np.nan

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

    vmin, vmax = 0, 35

    axes[0].imshow(rgb)
    axes[0].set_title("Sentinel-2 RGB (B02 / B03 / B04)")
    axes[0].axis("off")

    im_gedi = axes[1].imshow(gedi_m, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("GEDI Canopy Height [m]")
    axes[1].axis("off")
    fig.colorbar(im_gedi, ax=axes[1], shrink=0.75, label="Height (m)")

    fig.suptitle(filename, fontsize=13)

    stem = Path(filename).stem
    out_path = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Preview Europe canopy patches.")
    parser.add_argument("--data-path", type=str, default=DATA_PATH)
    parser.add_argument("--csv-dir", type=str, default=CSV_DIR)
    parser.add_argument("--metadata", type=str, default=METADATA)
    parser.add_argument(
        "--n", type=int, default=N_SAMPLES, help="Number of samples to visualize"
    )
    parser.add_argument("--out-dir", type=str, default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = _build_file_list(args.data_path, args.metadata, csv_dir=args.csv_dir)
    print(f"Found {len(files)} patches via {args.metadata}")

    dataset = EuropeCanopyDataset(files, img_size=256, val=True)
    print(f"Dataset: {len(dataset)} patches")
    print(f"Visualizing first {args.n} samples\n")

    sample_path = files[0]
    sample_data = np.load(sample_path)
    print(f"NPZ keys in first file: {list(sample_data.keys())}")
    for k in sample_data:
        print(f"  {k}: shape={sample_data[k].shape}, dtype={sample_data[k].dtype}")
    print()

    for i in range(min(args.n, len(dataset))):
        image, label, filename = dataset[i]
        print(
            f"[{i}] {filename}  image={tuple(image.shape)}  label={tuple(label.shape)}"
        )
        plot_sample(image, label, filename, args.out_dir)

    print(f"\nDone — {min(args.n, len(dataset))} previews written to {args.out_dir}/")


if __name__ == "__main__":
    main()
