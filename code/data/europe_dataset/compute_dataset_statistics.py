"""Compute and print statistics about the Europe canopy height dataset.

Reads both metadata CSVs, reproduces the train/val split logic from
visualize_val.py / build.py, and optionally samples NPZ files to report
the number of Sentinel-2 temporal observations per patch.

Output is written to dataset_statistics.txt (and also printed to stdout).

Usage:
    python compute_dataset_statistics.py [--data-path PATH] [--out dataset_statistics.txt]
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parents[3]))

from code.data.europe_dataset.dataset import _build_file_list

# ── Defaults ──────────────────────────────────────────────────────────────────
DATA_PATH = "/scratch/tmp/sligensa/datasets/europe_canopy"
CSV_DIR = str(Path(__file__).parent)
OUT_FILE = str(Path(__file__).parent / "dataset_statistics.txt")
VAL_SPLIT_SEED = 1234
FILE_CAP = 2000  # matches _build_file_list TODO cap


# ── Helpers ───────────────────────────────────────────────────────────────────


def val_split(all_files: list[str]) -> tuple[list[str], list[str]]:
    n_val = min(int(0.1 * len(all_files)), 1200)
    n_train = len(all_files) - n_val
    generator = torch.Generator().manual_seed(VAL_SPLIT_SEED)
    train_split, val_split_ = torch.utils.data.random_split(
        range(len(all_files)), [n_train, n_val], generator=generator
    )
    train_files = [all_files[i] for i in train_split.indices]
    val_files = [all_files[i] for i in val_split_.indices]
    return train_files, val_files


def sample_months(files: list[str], n: int = 50) -> list[int]:
    """Load up to n NPZ files and return the number of temporal months each has.

    Only meaningful for raw source files (key 'sentinel2_data'); preprocessed
    files (key 'sentinel2') have already been collapsed and return nothing.
    """
    months = []
    indices = np.linspace(0, len(files) - 1, min(n, len(files)), dtype=int)
    for idx in indices:
        try:
            data = np.load(files[idx])
            if "sentinel2_data" in data:
                months.append(data["sentinel2_data"].shape[0])
        except Exception:
            pass
    return months


def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "N/A"


def sep(char: str = "─", width: int = 72) -> str:
    return char * width


def section(title: str) -> str:
    return f"\n{sep('═')}\n  {title}\n{sep('═')}"


def fmt_table(rows: list[tuple], headers: list[str], col_widths: list[int]) -> str:
    fmt = "  " + "  ".join(f"{{:<{w}}}" for w in col_widths)
    header_line = fmt.format(*headers)
    divider = "  " + "  ".join("-" * w for w in col_widths)
    lines = [header_line, divider]
    for row in rows:
        lines.append(fmt.format(*[str(v) for v in row]))
    return "\n".join(lines)


# ── Core analysis ─────────────────────────────────────────────────────────────


def analyze_csv(name: str, df: pd.DataFrame) -> dict:
    return {
        "name": name,
        "total_rows": len(df),
        "unique_tiles": df["tile"].nunique(),
        "years": sorted(df["year"].unique().tolist()),
        "rows_per_year": df.groupby("year").size().to_dict(),
        "tiles_per_year": df.groupby("year")["tile"].nunique().to_dict(),
        "samples_per_tile": df.groupby("tile").size().describe().to_dict(),
        "tile_year_counts": df.groupby("tile")["year"].nunique().describe().to_dict(),
        "gedi_points": df["num_gedi_points"].describe().to_dict(),
        "height_median": df["q50"].describe().to_dict(),
    }


def build_report(
    df_nf: pd.DataFrame,
    df_fr: pd.DataFrame,
    data_path: str,
    csv_dir: str,
    check_months: bool,
) -> str:
    lines: list[str] = []
    W = 72

    # ── Header ────────────────────────────────────────────────────────────────
    lines += [
        sep("═", W),
        "  EUROPE CANOPY HEIGHT DATASET — STATISTICS".center(W),
        sep("═", W),
        f"  CSV directory : {csv_dir}",
        f"  Data path     : {data_path}",
        f"  Generated on  : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        sep("─", W),
    ]

    # ── Per-CSV overview ──────────────────────────────────────────────────────
    for df, label in [
        (df_nf, "metadata_no_france.csv"),
        (df_fr, "metadata_france.csv"),
    ]:
        stats = analyze_csv(label, df)
        lines += [
            section(label),
            f"  Total rows   : {stats['total_rows']:,}",
            f"  Unique tiles : {stats['unique_tiles']:,}",
            f"  Years covered: {stats['years'][0]} – {stats['years'][-1]}  ({len(stats['years'])} years)",
            "",
            "  Rows & tiles per year:",
            fmt_table(
                [
                    (y, f"{stats['rows_per_year'][y]:,}", stats["tiles_per_year"][y])
                    for y in stats["years"]
                ],
                ["Year", "Patches", "Tiles"],
                [6, 10, 8],
            ),
            "",
            "  Patches per tile (distribution):",
        ]
        desc = stats["samples_per_tile"]
        lines.append(
            f"    min={int(desc['min']):4d}  p25={int(desc['25%']):4d}  "
            f"median={int(desc['50%']):4d}  p75={int(desc['75%']):4d}  max={int(desc['max']):4d}"
        )
        lines.append("")
        lines.append("  Years observed per tile (distribution):")
        desc2 = stats["tile_year_counts"]
        lines.append(
            f"    min={int(desc2['min'])}  p25={desc2['25%']:.1f}  "
            f"median={desc2['50%']:.1f}  p75={desc2['75%']:.1f}  max={int(desc2['max'])}"
        )

        # tiles by number of years
        yr_counts = df.groupby("tile")["year"].nunique()
        yr_dist = Counter(yr_counts.values)
        lines.append("")
        lines.append("  Tiles grouped by number of years available:")
        lines.append(
            fmt_table(
                [
                    (
                        f"{k} year{'s' if k > 1 else ''}",
                        v,
                        pct(v, stats["unique_tiles"]),
                    )
                    for k, v in sorted(yr_dist.items())
                ],
                ["Years", "Tiles", "Share"],
                [8, 8, 8],
            )
        )

        lines.append("")
        lines.append("  GEDI points per patch (distribution):")
        g = stats["gedi_points"]
        lines.append(
            f"    min={int(g['min']):5d}  p25={int(g['25%']):5d}  "
            f"median={int(g['50%']):5d}  p75={int(g['75%']):5d}  max={int(g['max']):5d}  "
            f"mean={g['mean']:.1f}"
        )
        lines.append("")
        lines.append("  GEDI median canopy height q50 [m] (distribution):")
        h = stats["height_median"]
        lines.append(
            f"    min={h['min']:.2f}  p25={h['25%']:.2f}  "
            f"median={h['50%']:.2f}  p75={h['75%']:.2f}  max={h['max']:.2f}  "
            f"mean={h['mean']:.2f}"
        )

    # ── Train / Val split (no_france only — used for training) ───────────────
    lines += [
        section("TRAIN / VAL SPLIT  (metadata_no_france.csv, FILE_CAP=%d)" % FILE_CAP)
    ]

    files_nf = _build_file_list(data_path, "metadata_no_france.csv", csv_dir=csv_dir)
    total_used = len(files_nf)
    train_files, val_files = val_split(files_nf)
    n_train = len(train_files)
    n_val = len(val_files)

    lines += [
        f"  Total rows in CSV     : {len(df_nf):,}",
        f"  Files after cap       : {total_used:,}   (cap = {FILE_CAP})",
        f"  Train patches         : {n_train:,}  ({pct(n_train, total_used)})",
        f"  Val   patches         : {n_val:,}   ({pct(n_val, total_used)})",
        f"  Val split seed        : {VAL_SPLIT_SEED}",
        f"  Val cap               : min(10% × N, 1200)",
    ]

    # ── Combined overview ─────────────────────────────────────────────────────
    lines += [section("COMBINED OVERVIEW  (no_france + france)")]
    df_all = pd.concat([df_nf, df_fr], ignore_index=True)
    lines += [
        f"  Total patches (both CSVs): {len(df_all):,}",
        f"  Unique tiles             : {df_all['tile'].nunique():,}",
        f"    of which no-france     : {df_nf['tile'].nunique():,}  ({pct(df_nf['tile'].nunique(), df_all['tile'].nunique())})",
        f"    of which france        : {df_fr['tile'].nunique():,}  ({pct(df_fr['tile'].nunique(), df_all['tile'].nunique())})",
        "",
        "  Patches per year (combined):",
        fmt_table(
            [
                (
                    y,
                    f"{(df_all['year'] == y).sum():,}",
                    pct((df_all["year"] == y).sum(), len(df_all)),
                )
                for y in sorted(df_all["year"].unique())
            ],
            ["Year", "Patches", "Share"],
            [6, 10, 8],
        ),
    ]

    # ── Sentinel-2 temporal depth (months per patch) ──────────────────────────
    lines += [section("SENTINEL-2 TEMPORAL DEPTH  (months per patch)")]
    if check_months and os.path.isdir(data_path):
        months = sample_months(files_nf, n=50)
        if months:
            lines += [
                f"  Sampled {len(months)} patches from no-france split.",
                f"  min={min(months)}  median={int(np.median(months))}  max={max(months)}",
                "",
                "  Month count distribution:",
                fmt_table(
                    [
                        (k, v, pct(v, len(months)))
                        for k, v in sorted(Counter(months).items())
                    ],
                    ["Months", "Patches", "Share"],
                    [8, 8, 8],
                ),
            ]
        else:
            lines.append("  Could not load any NPZ files (check data-path).")
    else:
        lines += [
            "  Skipped — pass --check-months and a valid --data-path to enable.",
            "  (Only reports counts for raw source files with key 'sentinel2_data'.)",
        ]

    lines += ["", sep("═", W), "  END OF REPORT", sep("═", W)]
    return "\n".join(lines)


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Compute Europe dataset statistics.")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--csv-dir", default=CSV_DIR)
    parser.add_argument("--out", default=OUT_FILE, help="Output text file path")
    parser.add_argument(
        "--check-months",
        action="store_true",
        help="Load sample NPZ files to report number of Sentinel-2 months per patch",
    )
    args = parser.parse_args()

    df_nf = pd.read_csv(os.path.join(args.csv_dir, "metadata_no_france.csv"))
    df_fr = pd.read_csv(os.path.join(args.csv_dir, "metadata_france.csv"))

    report = build_report(df_nf, df_fr, args.data_path, args.csv_dir, args.check_months)

    print(report)

    out_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(report + "\n")
    print(f"\nWritten → {out_path}")


if __name__ == "__main__":
    main()
