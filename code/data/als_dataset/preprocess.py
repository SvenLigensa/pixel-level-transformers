"""Preprocess the OpenCanopy dataset.

Reads large TIF files (Sentinel-2, GEDI labels, ALS) produced by create_dataset.py,
tiles them into 256x256 patches via a sliding window, applies S-2 channel scaling,
and saves each valid patch as an NPZ file.

A patch is skipped if it contains no ALS labels (all ALS pixels are 0). Only groups
with all three components (S-2, GEDI, ALS) are processed.

Usage (SLURM or local):
    python preprocess.py [--workers N]

Output structure:
    DATA_DEST_PATH/
        <base_id>_row{r}_col{c}.npz
            sentinel2:  (12, 256, 256) float32, scaled to [0, 1]
            gedi:       (256, 256)     float32, in cm
            als:        (256, 256)     float32, in dm
"""

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import rasterio
from tqdm import tqdm

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_SOURCE_PATH = "/scratch/tmp/sligensa/datasets/open_canopy"
DATA_DEST_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"

# ── Constants ────────────────────────────────────────────────────────────────
PATCH_SIZE = 256

# Same scaling that was used during training
SCALING_DICT = {
    (1, 2, 3, 4): (0, 2000),
    (6, 7, 8, 9): (0, 6000),
    (0,): (0, 1000),
    (5, 10, 11): (0, 4000),
}


# ── Helpers ──────────────────────────────────────────────────────────────────
def scale_channels(s2: np.ndarray) -> np.ndarray:
    """Scale each S-2 channel to [0, 1] using the training-time ranges.

    Some tiles carry a +1000 reflectance offset (ESA processing baseline ≥04.00).
    We detect it via the median of B02/B03/B04 (channels 1–3, natural range
    [0, 2000]): forest scenes reliably sit well below 1000 without the offset
    and well above 1000 with it.  Using the median of three bands (not pooled
    with B01 whose natural max is only 1000) avoids the threshold being
    falsely crossed by bright-scene outliers.
    """
    if float(np.median(s2[1:4])) > 1000:
        s2 = s2 - 1000.0

    for channels, (min_val, max_val) in SCALING_DICT.items():
        for ch in channels:
            s2[ch] = np.clip(s2[ch], min_val, max_val)
            s2[ch] = (s2[ch] - min_val) / (max_val - min_val)
    return s2


def discover_file_groups(source_dir: str) -> list[dict]:
    """Group TIF files by their base identifier.

    Returns a list of dicts with keys 's2', 'gedi', 'als'.
    Only complete triples (all three present) are returned.
    """
    tif_files = sorted(f for f in os.listdir(source_dir) if f.endswith(".tif"))

    groups: dict[str, dict] = {}
    for fname in tif_files:
        path = os.path.join(source_dir, fname)

        if fname.endswith("_s2.tif"):
            base_id = fname.replace("_s2.tif", "")
            groups.setdefault(base_id, {})["s2"] = path

        elif fname.endswith("_gedi.tif"):
            base_id = fname.replace("_gedi.tif", "")
            groups.setdefault(base_id, {})["gedi"] = path

        elif re.match(r".*_10x10\.tif$", fname) and not fname.endswith(
            ("_s2.tif", "_gedi.tif")
        ):
            base_id = fname.replace(".tif", "")
            groups.setdefault(base_id, {})["als"] = path

    valid = []
    for base_id, paths in sorted(groups.items()):
        missing = [k for k in ("s2", "gedi", "als") if k not in paths]
        if missing:
            print(f"  [SKIP] {base_id}: missing {', '.join(missing)}")
        else:
            valid.append({"base_id": base_id, **paths})
    return valid


def _zero_invalid(
    patch: np.ndarray, nodata: float | None, upper_bound: float | None = None
) -> np.ndarray:
    """Replace nodata fill value, NaN, and out-of-range values with 0.

    Canopy height is non-negative; any negative value is a nodata artifact.
    Values above upper_bound are instrument/processing outliers and are also
    zeroed out. The project uses 0 as the 'no measurement' sentinel.
    """
    patch = np.nan_to_num(patch, nan=0.0)
    if nodata is not None and not np.isnan(nodata):
        patch = np.where(patch == nodata, 0.0, patch)
    patch = np.maximum(patch, 0.0)
    if upper_bound is not None:
        patch = np.where(patch > upper_bound, 0.0, patch)
    return patch


def process_group(group: dict, dest_dir: str = DATA_DEST_PATH) -> dict:
    """Tile one (S-2, GEDI, ALS) group into 256x256 patches.

    Uses rasterio windowed reads so only one 256x256 patch is in memory
    at a time (avoids OOM when many workers process large TIFs in parallel).
    Patches where all ALS pixels are 0 (no valid labels) are skipped.
    """
    base_id = group["base_id"]
    stats = {
        "base_id": base_id,
        "total_windows": 0,
        "skipped_no_als": 0,
        "saved": 0,
    }

    src_s2 = rasterio.open(group["s2"])
    src_gedi = rasterio.open(group["gedi"])
    src_als = rasterio.open(group["als"])

    h, w = src_s2.height, src_s2.width
    n_rows = h // PATCH_SIZE
    n_cols = w // PATCH_SIZE

    try:
        for ri in range(n_rows):
            for ci in range(n_cols):
                stats["total_windows"] += 1
                win = rasterio.windows.Window(
                    col_off=ci * PATCH_SIZE,
                    row_off=ri * PATCH_SIZE,
                    width=PATCH_SIZE,
                    height=PATCH_SIZE,
                )

                # Read ALS first — skip windows with no valid labels
                als_patch = src_als.read(1, window=win).astype(np.float32)
                als_patch = _zero_invalid(
                    als_patch, src_als.nodata, upper_bound=600
                )  # 60 m in dm
                if als_patch.max() == 0:
                    stats["skipped_no_als"] += 1
                    continue

                s2_patch = src_s2.read(window=win).astype(np.float32)
                s2_patch = scale_channels(s2_patch)

                gedi_patch = src_gedi.read(1, window=win).astype(np.float32)
                gedi_patch = _zero_invalid(
                    gedi_patch, src_gedi.nodata, upper_bound=6000
                )  # 60 m in cm

                out_path = os.path.join(dest_dir, f"{base_id}_row{ri}_col{ci}.npz")
                np.savez_compressed(
                    out_path, sentinel2=s2_patch, gedi=gedi_patch, als=als_patch
                )
                stats["saved"] += 1
    finally:
        src_s2.close()
        src_gedi.close()
        src_als.close()

    print(
        f"  {base_id}: {stats['saved']} saved, "
        f"{stats['skipped_no_als']} skipped (no ALS labels) "
        f"of {stats['total_windows']} windows"
    )
    return stats


# ── CLI / main ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Tile OpenCanopy TIFs into 256x256 NPZ patches."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 12)),
        help="Number of parallel workers (default: SLURM_CPUS_PER_TASK or 12)",
    )
    parser.add_argument(
        "--source", type=str, default=DATA_SOURCE_PATH, help="Source dir"
    )
    parser.add_argument(
        "--dest", type=str, default=DATA_DEST_PATH, help="Destination dir"
    )
    args = parser.parse_args()

    source_dir = args.source
    dest_dir = args.dest

    os.makedirs(dest_dir, exist_ok=True)

    print(f"Source : {source_dir}")
    print(f"Dest   : {dest_dir}")

    # ── Discover file groups ─────────────────────────────────────────────
    groups = discover_file_groups(source_dir)
    print(f"Found {len(groups)} valid file groups (S-2 + GEDI + ALS).\n")

    if not groups:
        print("Nothing to process.")
        return

    # ── Process ──────────────────────────────────────────────────────────
    workers = args.workers
    print(f"Using {workers} workers\n")

    all_stats: list[dict] = []

    # tqdm settings for non-interactive (SLURM) environments
    tqdm_kwargs = {}
    if not sys.stdout.isatty():
        tqdm_kwargs = dict(
            ncols=80, mininterval=60, miniters=1, ascii=True, dynamic_ncols=False
        )

    with ProcessPoolExecutor(max_workers=workers) as executor:
        all_stats = list(
            tqdm(
                executor.map(partial(process_group, dest_dir=dest_dir), groups),
                total=len(groups),
                desc="Tiling TIFs",
                **tqdm_kwargs,
            )
        )

    # ── Summary statistics ───────────────────────────────────────────────
    total_windows = sum(s["total_windows"] for s in all_stats)
    total_skipped_no_als = sum(s["skipped_no_als"] for s in all_stats)
    total_saved = sum(s["saved"] for s in all_stats)

    print("\n" + "=" * 70)
    print("  OVERALL STATISTICS")
    print("=" * 70)
    print(f"  File groups processed       : {len(all_stats)}")
    print(f"  Total {PATCH_SIZE}x{PATCH_SIZE} windows   : {total_windows}")
    print(f"  Saved patches               : {total_saved}")
    if total_windows > 0:
        print(
            f"  Skipped (no ALS labels)     : {total_skipped_no_als}"
            f"  ({total_skipped_no_als / total_windows * 100:.1f}%)"
        )
    print()


if __name__ == "__main__":
    main()
