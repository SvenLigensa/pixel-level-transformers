"""Preprocess the Europe canopy height dataset.

Reads source NPZ patches (multi-temporal Sentinel-2 + GEDI), applies temporal
collapsing and per-channel S-2 scaling, and writes ready-to-train NPZ files.

A patch is skipped if the output file already exists (resumable).

Usage (SLURM or local):
    python preprocess.py [--workers N] [--source PATH] [--dest PATH]

Output structure:
    DATA_DEST_PATH/
        samples/
            {TILE}/
                {TILE}_{sample_id}.npz
                    sentinel2:  (12, 256, 256) float32, scaled to [0, 1]
                    gedi:       (256, 256)     float32, canopy height in m
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[3]))

from code.data.europe_dataset.dataset import _build_file_list

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_SOURCE_PATH = "/cloud/wwu1/d_satdat/shared_satellite_data/datasets/canopy_height_prediction/ai4forest_random_s1_s2_12_12_256_256"
DATA_DEST_PATH = "/scratch/tmp/sligensa/datasets/europe_canopy"
CSV_DIR = str(Path(__file__).parent)

# ── Scaling ───────────────────────────────────────────────────────────────────
SCALING_DICT = {
    (1, 2, 3, 4): (0, 2000),
    (6, 7, 8, 9): (0, 6000),
    (0,): (0, 1000),
    (5, 10, 11): (0, 4000),
}


def scale_channels(s2: np.ndarray) -> np.ndarray:
    """Scale each S-2 channel to [0, 1] using per-channel reflectance ranges.

    Some tiles carry a +1000 reflectance offset (ESA processing baseline ≥04.00).
    We detect it via the median of B02/B03/B04 (channels 1–3, natural range
    [0, 2000]): forest scenes reliably sit well below 1000 without the offset
    and well above 1000 with it.
    """
    if float(np.median(s2[1:4])) > 1000:
        s2 = s2 - 1000.0

    for channels, (min_val, max_val) in SCALING_DICT.items():
        for ch in channels:
            s2[ch] = np.clip(s2[ch], min_val, max_val)
            s2[ch] = (s2[ch] - min_val) / (max_val - min_val)
    return s2


# ── Per-file processing ───────────────────────────────────────────────────────


def process_file(src_path: str, src_root: str, dest_root: str) -> str:
    """Preprocess one source NPZ and write the result.

    Returns 'skipped', 'saved', or 'error:<msg>'.
    """
    # Mirror the path structure: src_root/samples/T34UCB/… → dest_root/samples/T34UCB/…
    rel = os.path.relpath(src_path, start=src_root)
    dest_path = os.path.join(dest_root, rel)

    if os.path.exists(dest_path):
        return "skipped"

    try:
        data = np.load(src_path)

        # Sentinel-2: (months, 12, 256, 256) → median → (12, 256, 256) → scale
        s2 = data["sentinel2_data"].astype(np.float32)
        s2 = np.median(s2, axis=0)
        s2 = scale_channels(s2)

        # GEDI: (6, 256, 256) → sum over beam channels → (256, 256)
        gedi = data["gedi_data"].astype(np.float32).sum(axis=0)

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        np.savez_compressed(dest_path, sentinel2=s2, gedi=gedi)
        return "saved"
    except Exception as exc:
        return f"error:{exc}"


# ── CLI / main ────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Europe canopy NPZ patches."
    )
    parser.add_argument("--source", default=DATA_SOURCE_PATH, help="Source data dir")
    parser.add_argument("--dest", default=DATA_DEST_PATH, help="Destination data dir")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 12)),
        help="Parallel workers (default: SLURM_CPUS_PER_TASK or 12)",
    )
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)

    print(f"Source : {args.source}")
    print(f"Dest   : {args.dest}")
    print(f"Workers: {args.workers}")

    # Collect all files from both metadata CSVs
    all_files: list[str] = []
    for csv_name in ("metadata_no_france.csv", "metadata_france.csv"):
        csv_path = os.path.join(CSV_DIR, csv_name)
        if not os.path.exists(csv_path):
            print(f"  [SKIP] {csv_name} not found, skipping.")
            continue
        files = _build_file_list(args.source, csv_name, csv_dir=CSV_DIR)
        print(f"  {csv_name}: {len(files)} patches")
        all_files.extend(files)

    # Deduplicate (same tile/sample can appear in multiple CSVs in edge cases)
    all_files = list(dict.fromkeys(all_files))
    print(f"\nTotal unique patches: {len(all_files)}\n")

    tqdm_kwargs: dict = {}
    if not sys.stdout.isatty():
        tqdm_kwargs = dict(
            ncols=80, mininterval=60, miniters=1, ascii=True, dynamic_ncols=False
        )

    fn = partial(process_file, src_root=args.source, dest_root=args.dest)

    n_saved = n_skipped = n_errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in tqdm(
            executor.map(fn, all_files),
            total=len(all_files),
            desc="Preprocessing",
            **tqdm_kwargs,
        ):
            if result == "saved":
                n_saved += 1
            elif result == "skipped":
                n_skipped += 1
            else:
                n_errors += 1
                print(f"  {result}", flush=True)

    print(
        f"\nDone — saved: {n_saved}, skipped (already exist): {n_skipped}, errors: {n_errors}"
    )


if __name__ == "__main__":
    main()
