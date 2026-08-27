import gc

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import wandb
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import Patch
from scipy.ndimage import maximum_filter

from .my_logging import get_logger
from .wandb import create_colorbar, tensor_to_img

ALS_COLORS = ["#FF8A65", "#F4511E"]  # Deep Orange 300 & 600
GEDI_COLORS = ["#7986CB", "#3949AB"]  # Indigo 300 & 600

# Compact histogram accumulators for scatter / binned-error plots.
# Memory cost: ~115 KB (scatter) + ~86 KB (binned errors) — negligible even for large val sets.
_MAX_VIS_HEIGHT = 50
_SCATTER_BIN_EDGES = np.arange(0.0, _MAX_VIS_HEIGHT + 0.5, 0.5)  # 0.0, 0.5, ..., 50.0
_SCATTER_BINS = len(_SCATTER_BIN_EDGES) - 1  # 100
_LABEL_BINS = [
    (lo, lo + 5) for lo in range(5, _MAX_VIS_HEIGHT, 5)
]  # (5,10) ... (45,_MAX_VIS_HEIGHT)
_ERROR_RANGE = (-30.0, 30.0)
_ERROR_HIST_BINS = 1200  # 0.05 m resolution for accurate percentiles


def _allreduce_numpy(arr: np.ndarray) -> np.ndarray:
    """Sum a numpy array across all distributed ranks via a temporary CUDA tensor."""
    if dist.get_world_size() == 1:
        return arr
    t = torch.from_numpy(arr).cuda()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.cpu().numpy()


def _update_hists(
    preds_np: np.ndarray,
    labels_np: np.ndarray,
    scatter_hist: np.ndarray,
    binned_error_hists: np.ndarray,
) -> None:
    """Update scatter and per-bin error histograms from a batch of valid pixels."""
    errors_np = preds_np - labels_np
    h2d, _, _ = np.histogram2d(
        labels_np,
        preds_np,
        bins=[_SCATTER_BIN_EDGES, _SCATTER_BIN_EDGES],
    )
    scatter_hist += h2d.astype(np.int64)
    for i, (lo, hi) in enumerate(_LABEL_BINS):
        bin_mask = (labels_np >= lo) & (labels_np < hi)
        if bin_mask.any():
            h1d, _ = np.histogram(
                errors_np[bin_mask], bins=_ERROR_HIST_BINS, range=_ERROR_RANGE
            )
            binned_error_hists[i] += h1d.astype(np.int64)


def plot_binned_error_distribution(
    binned_error_hists: np.ndarray,
    label_bins: list,
    error_range: tuple = (-30.0, 30.0),
    title: str = "Binned Error Distribution",
    colors: list = GEDI_COLORS,
):
    """
    Box plot of (pred - label) errors per label bin, derived from count histograms.

    Args:
        binned_error_hists: (n_bins, n_error_bins) int64 count array.
        label_bins: list of (lo, hi) tuples in metres.
        error_range: (min, max) of the error histogram axis.
        title: figure title.
        colors: [facecolor, mediancolor] — use ALS_COLORS or GEDI_COLORS.

    Returns:
        matplotlib Figure (caller is responsible for plt.close).
    """
    n_error_bins = binned_error_hists.shape[1]
    edges = np.linspace(error_range[0], error_range[1], n_error_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def _quantile(hist, q):
        total = hist.sum()
        if total == 0:
            return np.nan
        cdf = np.cumsum(hist).astype(np.float64) / total
        return float(np.interp(q, cdf, centers))

    box_stats, positions, xticklabels = [], [], []
    for i, (lo, hi) in enumerate(label_bins):
        hist = binned_error_hists[i]
        if hist.sum() == 0:
            continue
        positions.append(i + 1)
        xticklabels.append(f"{lo}-{hi}m")
        box_stats.append(
            {
                "med": _quantile(hist, 0.50),
                "q1": _quantile(hist, 0.25),
                "q3": _quantile(hist, 0.75),
                "whislo": _quantile(hist, 0.05),
                "whishi": _quantile(hist, 0.95),
                "fliers": [],
            }
        )

    fig, ax = plt.subplots(figsize=(max(8, len(positions) * 1.3), 6))
    if box_stats:
        ax.bxp(
            box_stats,
            positions=positions,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor=colors[0], alpha=0.7),
            medianprops=dict(color=colors[1], linewidth=2),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
        )
    ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.8)
    if positions:
        ax.set_xticks(positions)
        ax.set_xticklabels(xticklabels, fontsize=10)
        ax.set_xlim(min(positions) - 0.6, max(positions) + 0.6)
    ax.set_xlabel("GEDI Label Bins")
    ax.set_ylabel("Error (m)  [pred − label]")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_binned_error_distribution_overlay(
    binned_error_hists_als: np.ndarray,
    binned_error_hists_gedi: np.ndarray,
    label_bins: list,
    error_range: tuple = (-30.0, 30.0),
    title: str = "Binned Error Distribution: ALS vs GEDI",
):
    """
    Side-by-side box plots of (pred - label) errors for ALS and GEDI on the same axes.

    Args:
        binned_error_hists_als:  (n_bins, n_error_bins) int64 count array for ALS.
        binned_error_hists_gedi: (n_bins, n_error_bins) int64 count array for GEDI.
        label_bins: list of (lo, hi) tuples in metres.
        error_range: (min, max) of the error histogram axis.
        title: figure title.

    Returns:
        matplotlib Figure (caller is responsible for plt.close).
    """
    n_error_bins = binned_error_hists_als.shape[1]
    edges = np.linspace(error_range[0], error_range[1], n_error_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def _quantile(hist, q):
        total = hist.sum()
        if total == 0:
            return np.nan
        cdf = np.cumsum(hist).astype(np.float64) / total
        return float(np.interp(q, cdf, centers))

    def _box(hist):
        if hist.sum() == 0:
            return None
        return {
            "med": _quantile(hist, 0.50),
            "q1": _quantile(hist, 0.25),
            "q3": _quantile(hist, 0.75),
            "whislo": _quantile(hist, 0.05),
            "whishi": _quantile(hist, 0.95),
            "fliers": [],
        }

    _EMPTY = {
        "med": np.nan,
        "q1": np.nan,
        "q3": np.nan,
        "whislo": np.nan,
        "whishi": np.nan,
        "fliers": [],
    }

    valid_positions, als_stats, gedi_stats, xticklabels = [], [], [], []
    for i, (lo, hi) in enumerate(label_bins):
        a = _box(binned_error_hists_als[i])
        g = _box(binned_error_hists_gedi[i])
        if a is None and g is None:
            continue
        valid_positions.append(i + 1)
        xticklabels.append(f"{lo}-{hi}m")
        als_stats.append(a or _EMPTY)
        gedi_stats.append(g or _EMPTY)

    offset = 0.2
    als_pos = [p - offset for p in valid_positions]
    gedi_pos = [p + offset for p in valid_positions]

    fig, ax = plt.subplots(figsize=(max(8, len(valid_positions) * 1.3), 6))
    _bxp_kw = dict(
        showfliers=False,
        patch_artist=True,
        widths=0.35,
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )
    if als_stats:
        ax.bxp(
            als_stats,
            positions=als_pos,
            boxprops=dict(facecolor=ALS_COLORS[0], alpha=0.7),
            medianprops=dict(color=ALS_COLORS[1], linewidth=2),
            **_bxp_kw,
        )
    if gedi_stats:
        ax.bxp(
            gedi_stats,
            positions=gedi_pos,
            boxprops=dict(facecolor=GEDI_COLORS[0], alpha=0.7),
            medianprops=dict(color=GEDI_COLORS[1], linewidth=2),
            **_bxp_kw,
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.8)
    if valid_positions:
        ax.set_xticks(valid_positions)
        ax.set_xticklabels(xticklabels, fontsize=10)
        ax.set_xlim(min(valid_positions) - 0.8, max(valid_positions) + 0.8)
    ax.set_xlabel("Label Bins")
    ax.set_ylabel("Error (m)  [pred − label]")
    ax.set_title(title)
    ax.legend(
        handles=[
            Patch(facecolor=ALS_COLORS[0], alpha=0.7, label="ALS"),
            Patch(facecolor=GEDI_COLORS[0], alpha=0.7, label="GEDI"),
        ]
    )
    fig.tight_layout()
    return fig


def plot_scatter_heatmap(
    scatter_hist: np.ndarray,
    scatter_max: float,
    mae: float = None,
    r2: float = None,
    xlabel: str = "Label (m)",
    ylabel: str = "Prediction (m)",
    title: str = "Label vs Prediction",
):
    """
    2-D density scatter from a pre-accumulated (label, pred) count histogram.

    Args:
        scatter_hist: (n_label_bins, n_pred_bins) int64 count array.
        scatter_max: upper axis limit in metres.
        mae: MAE value to annotate (optional).
        r2: R² value to annotate (optional).
        xlabel / ylabel / title: axis / figure labels.

    Returns:
        matplotlib Figure (caller is responsible for plt.close).
    """
    # Transpose so rows = prediction axis (y), columns = label axis (x)
    hist_log = np.log10(scatter_hist.T.astype(np.float64) + 1)

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(
        hist_log,
        origin="lower",
        extent=[0, scatter_max, 0, scatter_max],
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )
    ax.plot([0, scatter_max], [0, scatter_max], "k--", linewidth=1, alpha=0.8)

    ticks = np.arange(0, scatter_max + 1, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(0, scatter_max)
    ax.set_ylim(0, scatter_max)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if mae is not None and r2 is not None:
        ax.text(
            0.97,
            0.05,
            f"MAE = {mae:.2f} m\nR² = {r2:.3f}",
            transform=ax.transAxes,
            fontsize=11,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

    fig.colorbar(im, ax=ax, label="log₁₀(1 + count)")
    fig.tight_layout()
    return fig


def plot_scatter_heatmap_diff(
    scatter_hist_als: np.ndarray,
    scatter_hist_gedi: np.ndarray,
    scatter_max: float,
    title: str = "ALS − GEDI Density Difference",
):
    """
    Diverging heatmap of normalised ALS density minus normalised GEDI density.

    Deep Orange cells → ALS has higher relative density (model predicts ALS labels better).
    Indigo cells      → GEDI has higher relative density (model predicts GEDI labels better).
    White             → equal density.

    Args:
        scatter_hist_als:  (n_bins, n_bins) int64 ALS scatter count histogram.
        scatter_hist_gedi: (n_bins, n_bins) int64 GEDI scatter count histogram.
        scatter_max: upper axis limit in metres.
        title: figure title.

    Returns:
        matplotlib Figure (caller is responsible for plt.close).
    """
    _cmap = LinearSegmentedColormap.from_list(
        "als_gedi", [GEDI_COLORS[1], "white", ALS_COLORS[1]]
    )

    total_als = scatter_hist_als.sum()
    total_gedi = scatter_hist_gedi.sum()
    density_als = scatter_hist_als / max(total_als, 1)
    density_gedi = scatter_hist_gedi / max(total_gedi, 1)

    # Transpose so rows = prediction axis (y), columns = label axis (x)
    diff = (density_als - density_gedi).T
    vmax = np.abs(diff).max() or 1e-9
    # Symmetric log scale: linear within ±1 % of vmax to handle near-zero bins,
    # log beyond that so dense low-height bins don't saturate the colormap.
    norm = SymLogNorm(linthresh=vmax * 0.01, vmin=-vmax, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(
        diff,
        origin="lower",
        extent=[0, scatter_max, 0, scatter_max],
        aspect="auto",
        cmap=_cmap,
        norm=norm,
        interpolation="nearest",
    )
    ax.plot([0, scatter_max], [0, scatter_max], "k--", linewidth=1, alpha=0.8)

    ticks = np.arange(0, scatter_max + 1, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(0, scatter_max)
    ax.set_ylim(0, scatter_max)
    ax.set_xlabel("Label (m)")
    ax.set_ylabel("Prediction (m)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Δ density (ALS − GEDI)")
    fig.tight_layout()
    return fig


def sentinel2_rgb(
    image: torch.Tensor | np.ndarray,
    bands: tuple[int, int, int] = (3, 2, 1),
) -> np.ndarray:
    """Convert a Sentinel-2 multi-band image to an 8-bit RGB array.

    Args:
        image: (C, H, W) Sentinel-2 data, expected in [0, 1].
        bands: Channel indices for R, G, B. Default (3, 2, 1) = B04/B03/B02.

    Returns:
        (H, W, 3) uint8 ndarray.
    """
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().float().numpy()
    else:
        arr = image.astype(np.float32)

    rgb = np.stack([arr[b] for b in bands], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255).astype(np.uint8)


def dilate_labels(
    label_map: np.ndarray,
    size: int = 3,
) -> np.ndarray:
    """Dilate sparse GEDI/canopy labels for visualization.

    Uses a max filter to expand sparse label pixels into their neighborhood.

    Args:
        label_map: (H, W) float32 height values; 0 or NaN = no measurement.
        size: Kernel size for the max filter.

    Returns:
        (H, W) float32 ndarray with dilated labels.
    """
    # Treat NaN as 0 so valid labels expand into no-data regions, not the reverse.
    filled = np.nan_to_num(label_map, nan=0.0)
    dilated = maximum_filter(filled, size=size)
    return np.where(dilated == 0.0, np.nan, dilated)


@torch.no_grad()
def visualize_predictions(
    config, model, dataset, samples_seen: int = 0, epoch: int = 0
):
    if dist.get_rank() != 0:
        return

    logger = get_logger()
    logger.info("Starting visualization of selected validation patches")

    seen_fnames = set()
    visualize_indices = []
    for i, fname in enumerate(dataset.filenames):
        if fname in set(config.DATA.VISUALIZE_FILES) and fname not in seen_fnames:
            seen_fnames.add(fname)
            visualize_indices.append(i)
    if not visualize_indices:
        logger.warning("No files to visualize found in dataset.")
        return

    subset = torch.utils.data.Subset(dataset, visualize_indices)
    loader = torch.utils.data.DataLoader(
        subset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
    )

    model.eval()

    for _, (images, targets, filenames) in enumerate(loader):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        outputs = model(images)

        filename = filenames[0]
        current_target = targets[0]
        current_output = outputs[0].squeeze()

        h, w = current_target.shape[-2:]

        colorbar = create_colorbar(h, w // 10)
        full_img = np.concatenate(
            [
                sentinel2_rgb(images[0], bands=(3, 2, 1)),
                tensor_to_img(current_output),
                tensor_to_img(current_target),
                colorbar,
            ],
            axis=1,
        )

        # Log immediately instead of appending
        wandb.log(
            {
                f"qualitative_val/sample_{filename}": wandb.Image(full_img),
                "epoch": epoch,
            },
            commit=False,
        )

        del full_img, images, targets, outputs, current_output, current_target, colorbar
        torch.cuda.empty_cache()
        gc.collect()

    wandb.log({"samples_seen": samples_seen}, commit=True)

    logger.info("Finished visualization of selected validation patches")


@torch.no_grad()
def visualize_als(config, model, dataset, samples_seen: int = 0, epoch: int = 0):
    if dist.get_rank() != 0:
        return

    logger = get_logger()
    logger.info("Starting ALS visualization of selected validation patches")

    seen_fnames = set()
    visualize_indices = []
    for i, fname in enumerate(dataset.filenames):
        if fname in set(config.DATA.VISUALIZE_FILES) and fname not in seen_fnames:
            seen_fnames.add(fname)
            visualize_indices.append(i)
    if not visualize_indices:
        logger.warning("No VISUALIZE_FILES found in ALS dataset.")
        return

    subset = torch.utils.data.Subset(dataset, visualize_indices)
    loader = torch.utils.data.DataLoader(
        subset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
    )

    model.eval()

    for _, (images, gedi_targets, als_targets, filenames) in enumerate(loader):
        images = images.cuda(non_blocking=True)
        outputs = model(images)

        filename = filenames[0]
        prediction = outputs[0].squeeze()
        gedi = gedi_targets[0] / 100.0  # cm → m
        als = als_targets[0] / 10.0  # dm → m

        h, w = gedi.shape[-2:]
        colorbar = create_colorbar(h, w // 10)

        full_img = np.concatenate(
            [
                sentinel2_rgb(images[0], bands=(3, 2, 1)),
                tensor_to_img(prediction),
                tensor_to_img(gedi),
                tensor_to_img(als),
                colorbar,
            ],
            axis=1,
        )

        wandb.log(
            {f"als_qualitative/{filename}": wandb.Image(full_img), "epoch": epoch},
            commit=False,
        )

        del (
            full_img,
            images,
            gedi_targets,
            als_targets,
            outputs,
            prediction,
            gedi,
            als,
            colorbar,
        )
        torch.cuda.empty_cache()
        gc.collect()

    wandb.log({"samples_seen": samples_seen}, commit=True)

    logger.info("Finished ALS visualization of selected validation patches")
