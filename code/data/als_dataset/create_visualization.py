"""
Visualize a 512x512 crop from a triplet of co-registered raster files:
  - ALS LiDAR canopy height (in dm)
  - GEDI labels (channel 0)
  - Sentinel-2 multi-band imagery
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from code.utils.visualization import sentinel2_rgb

# ── Configuration ──────────────────────────────────────────────────────────
CROP_SIZE = 1024  # pixels
CROP_ORIGIN = (1024, 1024)  # (row, col) — top-left corner

# Example file triplet — adjust paths as needed
ALS_PATH = "/scratch/tmp/j_paul17/datasets/OpenCanopyXGEDIXECHOSAT/compressed_lidar_20210405374464_10x10.tif"
GEDI_PATH = "/scratch/tmp/j_paul17/datasets/OpenCanopyXGEDIXECHOSAT/compressed_lidar_20210405374464_10x10_gedi.tif"
S2_PATH = "/scratch/tmp/j_paul17/datasets/OpenCanopyXGEDIXECHOSAT/compressed_lidar_20210405374464_10x10_s2.tif"


# ── Helpers ────────────────────────────────────────────────────────────────
def read_crop(path: str, crop_origin: tuple, crop_size: int):
    """Read a (crop_size x crop_size) window from a raster file.
    Returns (data, profile) where data has shape (C, H, W).
    """
    with rasterio.open(path) as src:
        r0, c0 = crop_origin
        window = rasterio.windows.Window(
            col_off=c0, row_off=r0, width=crop_size, height=crop_size
        )
        data = src.read(window=window)
        profile = src.profile.copy()
        print(
            f"  {Path(path).name}: shape={src.shape}, dtype={src.dtypes[0]}, "
            f"bands={src.count}, nodata={src.nodata}"
        )
    return data, profile


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("Reading crops …")

    als, _ = read_crop(ALS_PATH, CROP_ORIGIN, CROP_SIZE)
    gedi, _ = read_crop(GEDI_PATH, CROP_ORIGIN, CROP_SIZE)
    s2, _ = read_crop(S2_PATH, CROP_ORIGIN, CROP_SIZE)

    # ── ALS: single-band canopy height in dm → m ──────────────────────────
    als_m = als[0].astype(np.float32) / 10.0  # dm → m
    als_m[als_m < 0] = np.nan  # mask nodata

    # ── GEDI: channel 0 = label ───────────────────────────────────────────
    gedi_label = gedi[0].astype(np.float32)
    gedi_label[gedi_label < 0] = np.nan

    # ── Sentinel-2: attempt true-colour RGB ───────────────────────────────
    # Common band orderings (adjust indices if yours differs):
    #   If bands are B02,B03,B04,…  → RGB = bands 3,2,1 (1-indexed) = [2,1,0]
    #   If bands are B04,B03,B02,…  → RGB = bands 1,2,3             = [0,1,2]
    n_bands = s2.shape[0]
    print(f"\n  Sentinel-2 bands available: {n_bands}")

    # Bands 0,1,2 = B02,B03,B04 (Blue,Green,Red) → (2,1,0) for proper RGB
    rgb = sentinel2_rgb(s2[:3].astype(np.float32) / 2000.0, bands=(2, 1, 0))

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    # 1) ALS canopy height
    im0 = axes[0].imshow(als_m, cmap="viridis")
    axes[0].set_title("ALS Canopy Height [m]")
    fig.colorbar(im0, ax=axes[0], shrink=0.75, label="Height (m)")

    # 2) GEDI label
    im1 = axes[1].imshow(gedi_label, cmap="magma")
    axes[1].set_title("GEDI Label (channel 0)")
    fig.colorbar(im1, ax=axes[1], shrink=0.75)

    # 3) Sentinel-2 RGB
    axes[2].imshow(rgb)
    axes[2].set_title("Sentinel-2 RGB (B04/B03/B02)")

    for ax in axes:
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

    fig.suptitle(
        f"Crop origin=({CROP_ORIGIN[0]}, {CROP_ORIGIN[1]}), "
        f"size={CROP_SIZE}×{CROP_SIZE}",
        fontsize=13,
    )

    out_path = "tile_preview.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved → {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
