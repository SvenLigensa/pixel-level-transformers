"""Compare Sentinel-2, GEDI, and ALS statistics between europe-canopy and open-canopy datasets.

Randomly samples N patches from each dataset and reports:
  - Per-channel S2 statistics (mean, std, key percentiles) side-by-side
    (both datasets are already normalised to [0, 1])
  - Per-channel delta (open-canopy minus europe-canopy) to surface distribution shifts
  - GEDI label sparsity and height distribution comparison (both converted to metres)
  - ALS height distribution (open-canopy only)

Optionally saves:
  - s2_histograms.png   — 12-panel overlaid per-channel histograms
  - s2_medians.png      — grouped bar chart of per-channel medians
  - gedi_histogram.png  — GEDI height distribution overlay
  - als_histogram.png   — ALS height distribution (open-canopy only)

Usage (from repo root):
    uv run python -m code.data.compare_datasets [--n N] [--seed S] [--plot] [--out-dir DIR]
"""

import argparse
import os
import random
import sys
from glob import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ── Defaults ───────────────────────────────────────────────────────────────────
EUROPE_DATA_PATH = "/scratch/tmp/sligensa/datasets/europe_canopy"
OPENCANOPY_DATA_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"
EUROPE_CSV_DIR = str(Path(__file__).parent / "europe_dataset")

N_FILES_DEFAULT = 200
N_PX_PER_FILE = 2000

PCTL_VALUES = [0, 1, 5, 25, 50, 75, 95, 99, 100]
PCTL_LABELS = ["p0", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "p100"]

SEP = "=" * 82
SUBSEP = "-" * 82

S2_CHANNEL_META = [
    (0, "B01", "Coastal aerosol"),
    (1, "B02", "Blue"),
    (2, "B03", "Green"),
    (3, "B04", "Red"),
    (4, "B05", "Red Edge 1"),
    (5, "B06", "Red Edge 2"),
    (6, "B07", "Red Edge 3"),
    (7, "B08", "NIR"),
    (8, "B8A", "NIR narrow"),
    (9, "B09", "Water vapour"),
    (10, "B11", "SWIR 1"),
    (11, "B12", "SWIR 2"),
]


# ── File discovery ─────────────────────────────────────────────────────────────


def discover_europe_files(
    data_path: str, csv_dir: str, n: int | None, seed: int
) -> list[str]:
    """Discover europe-canopy NPZ files via metadata CSV."""
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from code.data.europe_dataset.dataset import _build_file_list

    files = _build_file_list(data_path, "metadata_no_france.csv", csv_dir=csv_dir)
    if not files:
        raise FileNotFoundError(f"No europe-canopy files found at {data_path}")
    if n is not None and n < len(files):
        rng = random.Random(seed)
        return sorted(rng.sample(files, n))
    return files


def discover_opencanopy_files(data_path: str, n: int | None, seed: int) -> list[str]:
    """Discover open-canopy NPZ files via glob."""
    all_files = sorted(glob(os.path.join(data_path, "*.npz")))
    if not all_files:
        raise FileNotFoundError(f"No open-canopy .npz files found in {data_path}")
    if n is not None and n < len(all_files):
        rng = random.Random(seed)
        return sorted(rng.sample(all_files, n))
    return all_files


# ── Statistics accumulator ─────────────────────────────────────────────────────


class DatasetStats:
    """Accumulates S2, GEDI, and optionally ALS statistics by sampling pixels."""

    def __init__(self, name: str):
        self.name = name

        self._s2_samples: list[list[np.ndarray]] = [[] for _ in range(12)]
        self._gedi_nonzero: list[np.ndarray] = []
        self._gedi_sparsities: list[float] = []
        self._als_nonzero: list[np.ndarray] = []
        self._als_sparsities: list[float] = []

        self.n_files = 0
        self.has_als = False

        # Populated by finalize()
        self.s2: list[np.ndarray] = []
        self.gedi: np.ndarray = np.array([], dtype=np.float32)
        self.als: np.ndarray = np.array([], dtype=np.float32)
        self.gedi_sparsity_mean: float = float("nan")
        self.als_sparsity_mean: float = float("nan")

    def process_europe_file(
        self, path: str, n_px: int, rng: np.random.Generator
    ) -> None:
        d = np.load(path)
        if "sentinel2" not in d:
            return
        s2 = d["sentinel2"].astype(np.float32)  # (12, 256, 256), already [0, 1]
        self._accumulate_s2(s2, n_px, rng)
        self.n_files += 1

        if "gedi" in d:
            gedi = d["gedi"].astype(np.float32).ravel()  # (256, 256), already in m
            self._accumulate_gedi(gedi, n_px, rng)

    def process_opencanopy_file(
        self, path: str, n_px: int, rng: np.random.Generator
    ) -> None:
        d = np.load(path)
        if "sentinel2" not in d:
            return
        s2 = d["sentinel2"].astype(np.float32)  # already [0, 1]
        self._accumulate_s2(s2, n_px, rng)
        self.n_files += 1

        if "gedi" in d:
            gedi = d["gedi"].astype(np.float32).ravel() / 100.0  # cm → m
            self._accumulate_gedi(gedi, n_px, rng)

        if "als" in d:
            self.has_als = True
            als = d["als"].astype(np.float32).ravel() / 10.0  # dm → m
            self._als_sparsities.append(float(np.mean(als == 0)))
            nonzero = als[als > 0]
            if nonzero.size > 0:
                if nonzero.size > n_px:
                    nonzero = rng.choice(nonzero, size=n_px, replace=False)
                self._als_nonzero.append(nonzero)

    def _accumulate_s2(
        self, s2: np.ndarray, n_px: int, rng: np.random.Generator
    ) -> None:
        total_px = s2.shape[1] * s2.shape[2]
        idx = rng.choice(total_px, size=min(n_px, total_px), replace=False)
        for ch in range(12):
            self._s2_samples[ch].append(s2[ch].ravel()[idx])

    def _accumulate_gedi(
        self, gedi: np.ndarray, n_px: int, rng: np.random.Generator
    ) -> None:
        self._gedi_sparsities.append(float(np.mean(gedi == 0)))
        nonzero = gedi[gedi > 0]
        if nonzero.size > 0:
            if nonzero.size > n_px:
                nonzero = rng.choice(nonzero, size=n_px, replace=False)
            self._gedi_nonzero.append(nonzero)

    def finalize(self) -> None:
        self.s2 = [
            (
                np.concatenate(c).astype(np.float32)
                if c
                else np.array([], dtype=np.float32)
            )
            for c in self._s2_samples
        ]
        self.gedi = (
            np.concatenate(self._gedi_nonzero).astype(np.float32)
            if self._gedi_nonzero
            else np.array([], dtype=np.float32)
        )
        self.als = (
            np.concatenate(self._als_nonzero).astype(np.float32)
            if self._als_nonzero
            else np.array([], dtype=np.float32)
        )
        self.gedi_sparsity_mean = (
            float(np.mean(self._gedi_sparsities))
            if self._gedi_sparsities
            else float("nan")
        )
        self.als_sparsity_mean = (
            float(np.mean(self._als_sparsities))
            if self._als_sparsities
            else float("nan")
        )

    def s2_stats(self, ch: int) -> dict:
        px = self.s2[ch]
        if px.size == 0:
            return {}
        return {
            "n": px.size,
            "mean": float(np.mean(px)),
            "std": float(np.std(px)),
            "frac_clipped": float(np.mean(px >= 1.0)),
            "pctls": np.percentile(px, PCTL_VALUES),
        }

    def gedi_stats(self) -> dict:
        if self.gedi.size == 0:
            return {}
        return {
            "n": self.gedi.size,
            "mean": float(np.mean(self.gedi)),
            "std": float(np.std(self.gedi)),
            "pctls": np.percentile(self.gedi, PCTL_VALUES),
            "frac_5m": float(np.mean(self.gedi > 5)),
            "frac_10m": float(np.mean(self.gedi > 10)),
            "frac_20m": float(np.mean(self.gedi > 20)),
            "frac_30m": float(np.mean(self.gedi > 30)),
        }

    def als_stats(self) -> dict:
        if self.als.size == 0:
            return {}
        return {
            "n": self.als.size,
            "mean": float(np.mean(self.als)),
            "std": float(np.std(self.als)),
            "pctls": np.percentile(self.als, PCTL_VALUES),
            "frac_5m": float(np.mean(self.als > 5)),
            "frac_10m": float(np.mean(self.als > 10)),
            "frac_20m": float(np.mean(self.als > 20)),
            "frac_30m": float(np.mean(self.als > 30)),
        }


# ── Console output ─────────────────────────────────────────────────────────────


def print_s2_comparison(eu: DatasetStats, oc: DatasetStats) -> None:
    print(f"\n{SEP}")
    print("  SENTINEL-2 PER-CHANNEL STATISTICS")
    print("  (all values in [0, 1] space; both datasets already normalised)")
    print(SEP)

    header = (
        f"  {'ch':>2}  {'band':<3}  {'description':<16}  "
        f"{'mean':>6}  {'std':>6}  {'clip%':>5}  {'p5':>6}  {'p25':>6}  "
        f"{'p50':>6}  {'p75':>6}  {'p95':>6}  "
        f"  Δmean   Δmedian  flag"
    )
    print(header)
    print(
        f"  {'─'*2}  {'─'*3}  {'─'*16}  "
        + "─────  " * 6
        + " "
        + "─" * 7
        + "  "
        + "─" * 7
        + "  ─────"
    )

    for idx, band, desc in S2_CHANNEL_META:
        eu_s = eu.s2_stats(idx)
        oc_s = oc.s2_stats(idx)
        if not eu_s or not oc_s:
            print(f"  {idx:>2}  {band:<3}  {desc:<16}  (no data)")
            continue

        delta_mean = oc_s["mean"] - eu_s["mean"]
        delta_median = oc_s["pctls"][4] - eu_s["pctls"][4]

        flags = []
        if abs(delta_mean) > 0.05:
            flags.append("MEAN_SHIFT")
        if abs(delta_median) > 0.05:
            flags.append("MED_SHIFT")
        if abs(oc_s["std"] - eu_s["std"]) > 0.05:
            flags.append("STD_DIFF")

        def row(s: dict) -> str:
            return (
                f"{s['mean']:6.3f}  {s['std']:6.3f}  {s['frac_clipped']:5.1%}  "
                f"{s['pctls'][2]:6.3f}  {s['pctls'][3]:6.3f}  "
                f"{s['pctls'][4]:6.3f}  {s['pctls'][5]:6.3f}  {s['pctls'][6]:6.3f}"
            )

        flag_str = "  ".join(flags)
        print(
            f"  {idx:>2}  {band:<3}  {desc:<16}  "
            f"EU: {row(eu_s)}\n"
            f"  {idx:>2}  {band:<3}  {desc:<16}  "
            f"OC: {row(oc_s)}\n"
            f"  {'':<2}  {'':<3}  {'':<16}  "
            f"    {' '*40}  {delta_mean:+7.3f}  {delta_median:+7.3f}"
            + (f"  *** {flag_str}" if flags else "")
        )
        print(f"  {'─'*78}")


def print_gedi_comparison(eu: DatasetStats, oc: DatasetStats) -> None:
    print(f"\n{SEP}")
    print("  GEDI LABEL STATISTICS  (non-zero pixels only, converted to metres)")
    print("  europe-canopy: canopy height [m]  |  open-canopy: ÷ 100 [cm → m]")
    print(SEP)

    eu_g = eu.gedi_stats()
    oc_g = oc.gedi_stats()

    def pct(x: float) -> str:
        return f"{x:.1%}"

    col_eu, col_oc = "europe-canopy", "open-canopy"
    rows = [
        ("Files sampled", str(eu.n_files), str(oc.n_files)),
        (
            "GEDI sparsity (frac zero)",
            pct(eu.gedi_sparsity_mean),
            pct(oc.gedi_sparsity_mean),
        ),
        ("Non-zero samples", str(eu_g.get("n", "—")), str(oc_g.get("n", "—"))),
        (
            "mean  [m]",
            f"{eu_g['mean']:.2f}" if eu_g else "—",
            f"{oc_g['mean']:.2f}" if oc_g else "—",
        ),
        (
            "std   [m]",
            f"{eu_g['std']:.2f}" if eu_g else "—",
            f"{oc_g['std']:.2f}" if oc_g else "—",
        ),
    ]
    for lbl, v_eu, v_oc in rows:
        print(f"  {lbl:<32}  {v_eu:>14}  {v_oc:>12}")

    if eu_g and oc_g:
        print(
            f"\n  {'Percentile':<12}  {col_eu:>14}  {col_oc:>12}  {'Delta (OC−EU)':>13}"
        )
        print(f"  {'─'*12}  {'─'*14}  {'─'*12}  {'─'*13}")
        for lbl, v_eu, v_oc in zip(PCTL_LABELS, eu_g["pctls"], oc_g["pctls"]):
            delta = v_oc - v_eu
            print(f"  {lbl:<12}  {v_eu:14.2f}  {v_oc:12.2f}  {delta:+13.2f}")

        print(
            f"\n  {'Fraction above':<18}  {col_eu:>14}  {col_oc:>12}  {'Delta (OC−EU)':>13}"
        )
        print(f"  {'─'*18}  {'─'*14}  {'─'*12}  {'─'*13}")
        for thr, key in [
            (5, "frac_5m"),
            (10, "frac_10m"),
            (20, "frac_20m"),
            (30, "frac_30m"),
        ]:
            v_eu = eu_g[key]
            v_oc = oc_g[key]
            print(
                f"  {f'>{thr} m':<18}  {pct(v_eu):>14}  {pct(v_oc):>12}  {v_eu - v_oc:+13.1%}"
            )


def print_als_info(oc: DatasetStats) -> None:
    print(f"\n{SEP}")
    print(
        "  ALS LABEL STATISTICS  (open-canopy only, non-zero pixels, dm ÷ 10 → metres)"
    )
    print(SEP)

    if not oc.has_als or oc.als.size == 0:
        print("  No ALS data found.")
        return

    s = oc.als_stats()

    def pct(x: float) -> str:
        return f"{x:.1%}"

    print(f"  {'Files with ALS':<28}: {oc.n_files}")
    print(f"  {'ALS sparsity (frac zero)':<28}: {pct(oc.als_sparsity_mean)}")
    print(f"  {'Non-zero samples':<28}: {s['n']:,}")
    print(f"  {'mean  [m]':<28}: {s['mean']:.2f}")
    print(f"  {'std   [m]':<28}: {s['std']:.2f}")
    print()
    print(f"  {'Percentile':<12}  {'Value [m]':>10}")
    print(f"  {'─'*12}  {'─'*10}")
    for lbl, v in zip(PCTL_LABELS, s["pctls"]):
        print(f"  {lbl:<12}  {v:10.2f}")

    print(f"\n  {'Fraction above':<18}  {'ALS':>10}")
    print(f"  {'─'*18}  {'─'*10}")
    for thr, key in [
        (5, "frac_5m"),
        (10, "frac_10m"),
        (20, "frac_20m"),
        (30, "frac_30m"),
    ]:
        print(f"  {f'>{thr} m':<18}  {pct(s[key]):>10}")


# ── Plots ──────────────────────────────────────────────────────────────────────


def plot_s2_histograms(eu: DatasetStats, oc: DatasetStats, out_dir: str) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(18, 12), constrained_layout=True)
    fig.suptitle(
        "Sentinel-2 per-channel distributions: europe-canopy vs open-canopy",
        fontsize=13,
    )

    colors = {"europe-canopy": "#1f77b4", "open-canopy": "#ff7f0e"}
    bins = np.linspace(0, 1, 51)

    for ax, (idx, band, desc) in zip(axes.ravel(), S2_CHANNEL_META):
        for ds, color in zip((eu, oc), colors.values()):
            px = ds.s2[idx]
            if px.size == 0:
                continue
            ax.hist(
                px,
                bins=bins,
                density=True,
                alpha=0.55,
                color=color,
                label=ds.name,
                linewidth=0,
            )
            ax.axvline(float(np.median(px)), color=color, linewidth=1.2, linestyle="--")
        ax.set_title(f"ch{idx} {band}  ({desc})", fontsize=9)
        ax.set_xlabel("normalised value [0, 1]", fontsize=8)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=7)
        if idx == 0:
            ax.legend(fontsize=7)

    path = os.path.join(out_dir, "s2_histograms.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_s2_medians(eu: DatasetStats, oc: DatasetStats, out_dir: str) -> None:
    labels = [f"{band}\nch{idx}" for idx, band, _ in S2_CHANNEL_META]
    eu_meds = [
        float(np.median(eu.s2[idx])) if eu.s2[idx].size else 0
        for idx, *_ in S2_CHANNEL_META
    ]
    oc_meds = [
        float(np.median(oc.s2[idx])) if oc.s2[idx].size else 0
        for idx, *_ in S2_CHANNEL_META
    ]

    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    ax.bar(x - w / 2, eu_meds, w, label="europe-canopy", color="#1f77b4", alpha=0.85)
    ax.bar(x + w / 2, oc_meds, w, label="open-canopy", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Median normalised value [0, 1]")
    ax.set_title("Per-channel S2 median: europe-canopy vs open-canopy")
    ax.legend()
    ax.set_ylim(0, 1)
    ax.axhline(0, color="black", linewidth=0.5)

    path = os.path.join(out_dir, "s2_medians.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_gedi_histogram(eu: DatasetStats, oc: DatasetStats, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle("GEDI height distribution (non-zero pixels, metres)", fontsize=12)

    bins = np.linspace(0, 50, 51)
    colors = {"europe-canopy": "#1f77b4", "open-canopy": "#ff7f0e"}

    for ax, log_scale in zip(axes, (False, True)):
        for ds, color in zip((eu, oc), colors.values()):
            if ds.gedi.size == 0:
                continue
            ax.hist(
                ds.gedi,
                bins=bins,
                density=True,
                alpha=0.55,
                color=color,
                label=ds.name,
                linewidth=0,
            )
            ax.axvline(
                float(np.median(ds.gedi)),
                color=color,
                linewidth=1.3,
                linestyle="--",
                label=f"{ds.name} median",
            )
        ax.set_xlabel("Canopy height [m]")
        ax.set_ylabel("Density" + (" (log)" if log_scale else ""))
        if log_scale:
            ax.set_yscale("log")
            ax.set_title("Log scale")
        else:
            ax.set_title("Linear scale")
        ax.legend(fontsize=8)

    path = os.path.join(out_dir, "gedi_histogram.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_als_histogram(oc: DatasetStats, out_dir: str) -> None:
    if not oc.has_als or oc.als.size == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle(
        "ALS height distribution — open-canopy (non-zero pixels, metres)", fontsize=12
    )

    bins = np.linspace(0, 50, 51)
    color = "#2ca02c"

    for ax, log_scale in zip(axes, (False, True)):
        ax.hist(
            oc.als,
            bins=bins,
            density=True,
            alpha=0.75,
            color=color,
            label="ALS",
            linewidth=0,
        )
        ax.axvline(
            float(np.median(oc.als)),
            color=color,
            linewidth=1.3,
            linestyle="--",
            label="median",
        )
        ax.set_xlabel("Canopy height [m]")
        ax.set_ylabel("Density" + (" (log)" if log_scale else ""))
        if log_scale:
            ax.set_yscale("log")
            ax.set_title("Log scale")
        else:
            ax.set_title("Linear scale")
        ax.legend(fontsize=8)

    path = os.path.join(out_dir, "als_histogram.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare S2 and GEDI statistics between europe-canopy and open-canopy."
    )
    parser.add_argument(
        "--europe", default=EUROPE_DATA_PATH, help="europe-canopy data dir"
    )
    parser.add_argument(
        "--opencanopy", default=OPENCANOPY_DATA_PATH, help="open-canopy data dir"
    )
    parser.add_argument(
        "--csv-dir",
        default=EUROPE_CSV_DIR,
        help="Dir containing metadata CSVs for europe-canopy",
    )
    parser.add_argument(
        "--n", type=int, default=N_FILES_DEFAULT, help="Files to sample per dataset"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="Save comparison plots")
    parser.add_argument("--out-dir", default=".", help="Directory for saved plots")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print(SEP)
    print("  DATASET COMPARISON: europe-canopy  vs  open-canopy")
    print(SEP)

    eu_files = discover_europe_files(args.europe, args.csv_dir, args.n, args.seed)
    oc_files = discover_opencanopy_files(args.opencanopy, args.n, args.seed)

    print(f"  europe-canopy  : {len(eu_files)} files sampled  (from {args.europe})")
    print(f"  open-canopy    : {len(oc_files)} files sampled  (from {args.opencanopy})")
    print(f"  Pixels/channel/file : {N_PX_PER_FILE}  |  seed: {args.seed}")
    print()

    eu_stats = DatasetStats("europe-canopy")
    oc_stats = DatasetStats("open-canopy")

    print("  Processing europe-canopy files ...")
    for path in tqdm(eu_files, ncols=80):
        eu_stats.process_europe_file(path, N_PX_PER_FILE, rng)

    print("  Processing open-canopy files ...")
    for path in tqdm(oc_files, ncols=80):
        oc_stats.process_opencanopy_file(path, N_PX_PER_FILE, rng)

    eu_stats.finalize()
    oc_stats.finalize()

    print_s2_comparison(eu_stats, oc_stats)
    print_gedi_comparison(eu_stats, oc_stats)
    print_als_info(oc_stats)

    if args.plot:
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"\n{SEP}")
        print(f"  PLOTS  →  {args.out_dir}")
        print(SEP)
        plot_s2_histograms(eu_stats, oc_stats, args.out_dir)
        plot_s2_medians(eu_stats, oc_stats, args.out_dir)
        plot_gedi_histogram(eu_stats, oc_stats, args.out_dir)
        plot_als_histogram(oc_stats, args.out_dir)

    print()


if __name__ == "__main__":
    main()
