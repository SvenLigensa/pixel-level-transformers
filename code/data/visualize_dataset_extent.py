"""Visualize the geographical extent of dataset splits on a static PNG map.

Three splits are overlaid:
  - Europe train  (95% of metadata_no_france.csv, random split seed=1234)  → light grey
  - Europe val    (5%  of metadata_no_france.csv, same split)               → dark grey
  - ALS val       (OpenCanopy France; source TIF files via --als-source-dir) → black

Each patch centroid is converted from its tile's UTM CRS to WGS84.

Usage:
    uv run python code/data/visualize_datasets_extent.py
    uv run python code/data/visualize_datasets_extent.py \\
        --als-source-dir /scratch/tmp/sligensa/datasets/open_canopy \\
        --out extent_map.png
"""

import argparse
import os
from glob import glob
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import numpy as np
import pandas as pd
import pyproj
import rasterio
import torch
import torch.utils.data

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_DIR = Path(__file__).parent / "europe_dataset"

LON_MIN, LON_MAX = -12.5, 42.5
LAT_MIN, LAT_MAX = 34, 53.5

# ── coordinate helpers ────────────────────────────────────────────────────────

_tx_cache: dict[str, pyproj.Transformer] = {}


def _transformer(epsg: str) -> pyproj.Transformer:
    if epsg not in _tx_cache:
        _tx_cache[epsg] = pyproj.Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
    return _tx_cache[epsg]


def _tile_epsg(tile: str) -> str:
    zone = int(tile[1:3])
    band = tile[3]
    base = 32600 if band >= "N" else 32700
    return f"EPSG:{base + zone}"


def utm_to_wgs84(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    lons = np.empty(len(df), dtype=np.float64)
    lats = np.empty(len(df), dtype=np.float64)
    for tile, group in df.groupby("tile"):
        tx = _transformer(_tile_epsg(tile))
        lon, lat = tx.transform(
            group["longitude"].to_numpy(), group["latitude"].to_numpy()
        )
        lons[group.index] = lon
        lats[group.index] = lat
    return lons, lats


# ── data loaders ─────────────────────────────────────────────────────────────


def load_europe_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, val_df) replicating the exact split used in training."""
    df = pd.read_csv(CSV_DIR / "metadata_no_france.csv")
    n_val = int(0.05 * len(df))
    n_train = len(df) - n_val
    gen = torch.Generator().manual_seed(1234)
    train_subset, val_subset = torch.utils.data.random_split(
        range(len(df)), [n_train, n_val], generator=gen
    )
    train_df = df.iloc[list(train_subset.indices)].reset_index(drop=True)
    val_df = df.iloc[list(val_subset.indices)].reset_index(drop=True)
    return train_df, val_df


def load_als_tiles(source_dir: str) -> pd.DataFrame | None:
    """Return WGS84 centroids of ALS tiles found in source_dir."""
    tifs = sorted(glob(os.path.join(source_dir, "*_10x10.tif")))
    if not tifs:
        tifs = sorted(glob(os.path.join(source_dir, "*_s2.tif")))
    if not tifs:
        return None

    records = []
    for path in tifs:
        with rasterio.open(path) as src:
            b = src.bounds
            tx = pyproj.Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            lon, lat = tx.transform((b.left + b.right) / 2, (b.bottom + b.top) / 2)
        records.append({"lon": lon, "lat": lat, "name": os.path.basename(path)})
    return pd.DataFrame(records)


# ── figure ────────────────────────────────────────────────────────────────────


def build_figure(
    train_lons: np.ndarray,
    train_lats: np.ndarray,
    val_lons: np.ndarray,
    val_lats: np.ndarray,
    als_df: pd.DataFrame | None,
) -> plt.Figure:
    proj = ccrs.PlateCarree()
    lon_range = LON_MAX - LON_MIN
    lat_range = LAT_MAX - LAT_MIN
    fig_w = lon_range * np.cos(np.radians((LAT_MIN + LAT_MAX) / 2)) / lat_range * 7
    fig, ax = plt.subplots(figsize=(fig_w, 7), dpi=200, subplot_kw={"projection": proj})

    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=proj)

    ax.add_feature(cfeature.LAND, facecolor="#f8f8f8", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=0)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"),
        linewidth=0.4,
        edgecolor="#888888",
        zorder=1,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("10m"),
        linewidth=0.3,
        edgecolor="#aaaaaa",
        linestyle="-",
        zorder=1,
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.4,
        color="#cccccc",
        alpha=0.8,
        x_inline=False,
        y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False

    ax.scatter(
        train_lons,
        train_lats,
        s=1.5,
        c="#cccccc",
        linewidths=0,
        alpha=0.4,
        rasterized=True,
        label=f"Training  ({len(train_lons):,} patches)",
        transform=proj,
        zorder=2,
    )
    ax.scatter(
        val_lons,
        val_lats,
        s=1.5,
        c="#555555",
        linewidths=0,
        alpha=0.7,
        rasterized=True,
        label=f"Validation  ({len(val_lons):,} patches)",
        transform=proj,
        zorder=3,
    )
    if als_df is not None:
        ax.scatter(
            als_df["lon"],
            als_df["lat"],
            s=25,
            c="black",
            marker="s",
            linewidths=0,
            label=f"Open-Canopy Validation  ({len(als_df):,} tiles)",
            transform=proj,
            zorder=4,
        )

    legend = ax.legend(
        loc="upper center",
        ncols=3,
        framealpha=0.9,
        edgecolor="#cccccc",
        fontsize=9,
        bbox_to_anchor=(0.5, 1.0),
    )
    for handle in legend.legend_handles:
        handle.set_sizes([30])
        handle.set_alpha(1.0)

    fig.tight_layout()
    return fig


# ── main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--als-source-dir",
        default=None,
        help="Directory containing ALS *_10x10.tif source files (optional)",
    )
    parser.add_argument(
        "--out",
        default="dataset_extent.png",
        help="Output PNG path (default: dataset_extent.png)",
    )
    args = parser.parse_args()

    print("Loading Europe splits…")
    train_df, val_df = load_europe_splits()
    print(f"  train: {len(train_df):,}   val: {len(val_df):,}")

    print("Converting UTM → WGS84…")
    train_lons, train_lats = utm_to_wgs84(train_df)
    val_lons, val_lats = utm_to_wgs84(val_df)

    als_df = None
    if args.als_source_dir:
        print(f"Loading ALS tiles from {args.als_source_dir}…")
        als_df = load_als_tiles(args.als_source_dir)
        if als_df is None:
            print("  No *_10x10.tif or *_s2.tif files found — skipping ALS layer.")
        else:
            print(f"  Found {len(als_df)} ALS tiles.")
    else:
        print("No --als-source-dir provided — ALS layer omitted.")

    print("Building figure…")
    fig = build_figure(train_lons, train_lats, val_lons, val_lats, als_df)

    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
