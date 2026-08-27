"""Compute and visualize the spatial distribution of co-located ALS+GEDI labels.

For each pixel position (i, j) in the 256×256 grid, counts how many patches
have both a valid ALS measurement (als > 0) and a valid GEDI measurement
(gedi > 0) at that location and renders the result as a heatmap.

Efficiency strategy: workers process batches of patches and return partial
count arrays, so inter-process communication is proportional to the number
of batches, not the number of patches.

The computed count map is cached to --cache (default: label_distribution.npz)
and reloaded automatically on subsequent runs. Pass --recompute to ignore the
cache and recompute from scratch.

Usage:
    uv run python code/data/als_dataset/visualize_label_distribution.py \
        [--data-path PATH] [--workers N] [--batch-size N] \
        [--cache PATH] [--recompute] [--out PATH]
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

DATA_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"


def _count_batch(paths: list[str]) -> np.ndarray:
    """Accumulate a (256, 256) int32 count of pixels where als>0 and gedi>0."""
    acc = np.zeros((256, 256), dtype=np.int32)
    for path in paths:
        try:
            data = np.load(path, allow_pickle=False)
            acc += (data["als"] > 0) & (data["gedi"] > 0)
        except Exception:
            pass
    return acc


def main():
    parser = argparse.ArgumentParser(
        description="Visualize spatial ALS+GEDI label distribution across all patches."
    )
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument(
        "--cache",
        default=str(Path(__file__).parent / "label_distribution.npz"),
        help="Path to cache file for the count map (NPZ)",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore existing cache and recompute from scratch",
    )
    parser.add_argument(
        "--out", default=str(Path(__file__).parent / "label_distribution.png")
    )
    args = parser.parse_args()

    # ── Load from cache or recompute ──────────────────────────────────────────
    if not args.recompute and os.path.exists(args.cache):
        print(f"Loading cached count map from {args.cache} …")
        cached = np.load(args.cache, allow_pickle=False)
        count_map = cached["count_map"]
        n_total = int(cached["n_total"])
        print(f"  Loaded ({n_total:,} patches)")
    else:
        files = sorted(glob(os.path.join(args.data_path, "*.npz")))
        if not files:
            raise FileNotFoundError(f"No .npz files found in {args.data_path}")
        print(f"Found {len(files):,} patches")

        batches = [
            files[i : i + args.batch_size]
            for i in range(0, len(files), args.batch_size)
        ]
        print(
            f"Processing {len(batches):,} batches × {args.batch_size} "
            f"using {args.workers} workers …"
        )

        count_map = np.zeros((256, 256), dtype=np.int64)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for partial_count in tqdm(
                pool.map(_count_batch, batches), total=len(batches), unit="batch"
            ):
                count_map += partial_count

        n_total = len(files)
        np.savez_compressed(args.cache, count_map=count_map, n_total=n_total)
        print(f"Cached → {args.cache}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.imsave(args.out, count_map, cmap="viridis")
    print(f"Saved → {args.out}")

    # Summary statistics
    nonzero = count_map[count_map > 0]
    print(
        f"\nCoverage summary (over {256 * 256:,} pixels):\n"
        f"  Pixels with ≥1 valid label : {len(nonzero):,} "
        f"({100 * len(nonzero) / (256 * 256):.1f}%)\n"
        f"  Max coverage               : {count_map.max():,} "
        f"patches ({100 * count_map.max() / n_total:.1f}%)\n"
        f"  Mean coverage (nonzero px) : {nonzero.mean():.1f} "
        f"patches ({100 * nonzero.mean() / n_total:.1f}%)"
    )


if __name__ == "__main__":
    main()
