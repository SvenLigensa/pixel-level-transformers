"""Scatterplot heatmap comparing ALS labels (x) vs GEDI labels (y).

Only pixels where both labels exist and ALS > N metres are included.

Usage:
    uv run python code/data/als_dataset/scatterplot_als_gedi.py
    uv run python code/data/als_dataset/scatterplot_als_gedi.py --data-path /path/to/patches --min-als 10 --out scatter.html
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[3]))

from glob import glob

import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm

DATA_PATH = "/scratch/tmp/sligensa/datasets/open_canopy_processed"
OUT_PATH = "scatter_als_gedi.html"
DEFAULT_MIN_ALS = 5  # metres
AXIS_MAX = 60.0
TICK_STEP = 5.0


def main():
    parser = argparse.ArgumentParser(description="ALS vs GEDI scatterplot heatmap.")
    parser.add_argument("--data-path", type=str, default=DATA_PATH)
    parser.add_argument(
        "--min-als",
        type=int,
        default=DEFAULT_MIN_ALS,
        help="Minimum ALS height in metres (default: %(default)s)",
    )
    parser.add_argument("--out", type=str, default=OUT_PATH, help="Output HTML path")
    args = parser.parse_args()

    cache_path = os.path.join(
        args.data_path, f"_scatter_cache_minALS{args.min_als}.npz"
    )

    if os.path.exists(cache_path):
        print(f"Loading cached histogram from {cache_path}")
        cache = np.load(cache_path)
        h, xedges, yedges = cache["h"], cache["xedges"], cache["yedges"]
        print(f"Valid pixels: {int(h.sum()):,}")
    else:
        files = sorted(glob(os.path.join(args.data_path, "*.npz")))
        if not files:
            raise FileNotFoundError(f"No .npz files found in {args.data_path}")

        als_vals, gedi_vals = [], []
        n_skipped = 0
        n_points = 0
        bar = tqdm(files, unit="patch", dynamic_ncols=True)
        for path in bar:
            try:
                data = np.load(path)
                if "als" not in data.files or "gedi" not in data.files:
                    continue

                als_m = data["als"].astype(np.float32) / 10.0  # dm → m
                gedi_m = data["gedi"].astype(np.float32) / 100.0  # cm → m
            except Exception:
                n_skipped += 1
                continue

            mask = (als_m > args.min_als) & (gedi_m > 0)
            als_vals.append(als_m[mask])
            gedi_vals.append(gedi_m[mask])
            n_points += int(mask.sum())
            bar.set_postfix(points=f"{n_points:,}", skipped=n_skipped)

        if n_skipped:
            print(f"Skipped {n_skipped} corrupted file(s).")

        if not als_vals:
            raise RuntimeError("No valid pixels found after filtering.")

        als_all = np.concatenate(als_vals)
        gedi_all = np.concatenate(gedi_vals)
        print(f"Valid pixels: {len(als_all):,}")

        bins = int(AXIS_MAX)  # 1 m bins
        h, xedges, yedges = np.histogram2d(
            als_all, gedi_all, bins=bins, range=[[0, AXIS_MAX], [0, AXIS_MAX]]
        )
        np.savez(cache_path, h=h, xedges=xedges, yedges=yedges)
        print(f"Cached histogram → {cache_path}")

    h_log = np.log10(h + 1).T  # transpose: x=cols → heatmap rows=y

    tick_vals = list(np.arange(0, AXIS_MAX + TICK_STEP, TICK_STEP))
    axis_cfg = dict(
        range=[0, AXIS_MAX],
        tickmode="array",
        tickvals=tick_vals,
        ticktext=[str(int(v)) for v in tick_vals],
        showgrid=True,
        gridcolor="rgba(255,255,255,0.15)",
        gridwidth=1,
        zeroline=False,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            z=h_log,
            x=xedges,
            y=yedges,
            customdata=h.T,
            colorscale="magma",
            colorbar=dict(title="log₁₀(1 + count)"),
            zsmooth=False,
            hovertemplate="ALS: %{x:.1f} m<br>GEDI: %{y:.1f} m<br>pixels: %{customdata:,}<extra></extra>",
        )
    )

    # 1:1 reference line
    fig.add_trace(
        go.Scatter(
            x=[0, AXIS_MAX],
            y=[0, AXIS_MAX],
            mode="lines",
            line=dict(color="rgba(255,255,255,0.5)", width=1, dash="dash"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=f"ALS vs GEDI canopy height  (ALS > {args.min_als} m, n = {int(h.sum()):,})",
        xaxis=dict(title=f"ALS canopy height [m]  (> {args.min_als} m)", **axis_cfg),
        yaxis=dict(title="GEDI canopy height [m]", **axis_cfg),
        width=700,
        height=650,
        paper_bgcolor="#111",
        plot_bgcolor="#111",
        font=dict(color="white"),
    )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.write_html(args.out)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
