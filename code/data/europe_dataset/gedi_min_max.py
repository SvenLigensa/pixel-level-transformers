"""Determine the minimum and maximum GEDI canopy height in the Europe dataset.

Scans the preprocessed NPZ patches listed in the metadata CSVs and reports the
global min/max over all valid GEDI label pixels (0 = no measurement, ignored).

Usage:
    python gedi_min_max.py [--data-path PATH] [--csv-dir DIR] [--workers N]
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

DATA_PATH = "/scratch/tmp/sligensa/datasets/europe_canopy"
CSV_DIR = str(Path(__file__).parent)
CSVS = ["metadata_no_france.csv", "metadata_france.csv"]
WORKERS = 32


def collect_label_paths(data_path: str, csv_dir: str) -> list[str]:
    paths = []
    for csv in CSVS:
        csv_path = os.path.join(csv_dir, csv)
        if not os.path.isfile(csv_path):
            continue
        df = pd.read_csv(csv_path)
        for tile, sample_id in zip(df["tile"], df["sample_id"]):
            paths.append(
                os.path.join(data_path, "samples", tile, f"{tile}_{sample_id}.npz")
            )
    return paths


def file_valid_values(path: str) -> np.ndarray | None:
    """Return the valid GEDI pixel values, or None if the file is missing."""
    if not os.path.isfile(path):
        return None
    gedi = np.load(path)["gedi"]
    return gedi[gedi != 0]  # 0 = no measurement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--csv-dir", default=CSV_DIR)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    n_files = 0
    n_missing = 0
    chunks = []

    paths = collect_label_paths(args.data_path, args.csv_dir)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(file_valid_values, paths)
        for result in tqdm(
            results, total=len(paths), desc="Scanning GEDI labels", unit="patch"
        ):
            if result is None:
                n_missing += 1
                continue
            if result.size:
                chunks.append(result)
            n_files += 1

    print(f"Files scanned : {n_files:,}")
    print(f"Files missing : {n_missing:,}")

    if not chunks:
        print("No valid GEDI measurements found.")
        return

    values = np.concatenate(chunks)
    quantiles = [5, 25, 50, 75, 95]
    q_values = np.percentile(values, quantiles)

    print(f"Valid pixels  : {values.size:,}")
    print(f"Min GEDI height: {values.min():.4f} m")
    print(f"Max GEDI height: {values.max():.4f} m")
    for q, v in zip(quantiles, q_values):
        print(f"  {q:2d}% quantile : {v:.4f} m")


if __name__ == "__main__":
    main()
