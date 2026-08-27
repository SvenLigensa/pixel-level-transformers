"""Determine min/max and quantiles of the ALS and GEDI labels (OpenCanopy).

Scans the preprocessed NPZ patches and reports, separately for the ALS and GEDI
labels, the global min/max and the 5/25/50/75/95% quantiles over all valid label
pixels (0 = no measurement, ignored).

Only complete triples (patches containing an 'als' array) are considered, matching
OpenCanopyDataset. Heights are reported in meters: GEDI is stored in cm (÷100) and
ALS in dm (÷10), the same conversions applied in validate_als.

Usage:
    python als_gedi_min_max.py [--data-path PATH] [--workers N]
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
from tqdm import tqdm

DATA_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"
WORKERS = 32
# Unit conversions to meters (see validate_als in code/main.py).
SCALE = {"gedi": 1 / 100, "als": 1 / 10}


def collect_label_paths(data_path: str) -> list[str]:
    return sorted(glob(os.path.join(data_path, "*.npz")))


def file_valid_values(path: str) -> dict[str, np.ndarray] | None:
    """Return valid GEDI/ALS pixel values (in meters), or None if incomplete."""
    if not os.path.isfile(path):
        return None
    data = np.load(path)
    if "als" not in data.files:  # only complete triples, matches OpenCanopyDataset
        return None
    out = {}
    for key, scale in SCALE.items():
        label = data[key]
        valid = label[label != 0]  # 0 = no measurement
        out[key] = valid.astype(np.float64) * scale
    return out


def report(name: str, chunks: list[np.ndarray]) -> None:
    if not chunks:
        print(f"\n{name}: no valid measurements found.")
        return
    values = np.concatenate(chunks)
    quantiles = [5, 25, 50, 75, 95]
    q_values = np.percentile(values, quantiles)
    print(f"\n{name} labels")
    print(f"  Valid pixels  : {values.size:,}")
    print(f"  Min height    : {values.min():.4f} m")
    print(f"  Max height    : {values.max():.4f} m")
    for q, v in zip(quantiles, q_values):
        print(f"  {q:2d}% quantile : {v:.4f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    n_files = 0
    n_incomplete = 0
    chunks = {"gedi": [], "als": []}

    paths = collect_label_paths(args.data_path)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(file_valid_values, paths)
        for result in tqdm(
            results, total=len(paths), desc="Scanning ALS/GEDI labels", unit="patch"
        ):
            if result is None:
                n_incomplete += 1
                continue
            for key in chunks:
                if result[key].size:
                    chunks[key].append(result[key])
            n_files += 1

    print(f"Files scanned    : {n_files:,}")
    print(f"Files incomplete : {n_incomplete:,}  (missing or no 'als' array)")

    report("GEDI", chunks["gedi"])
    report("ALS", chunks["als"])


if __name__ == "__main__":
    main()
