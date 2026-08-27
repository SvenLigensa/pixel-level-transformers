"""Block-boundary artifact metric for dense regression residuals.

Measures whether prediction residuals have systematically larger first
differences at columns/rows aligned with a periodic grid (patch, window,
or stitching seams) than in the interior.

The construction follows the classic JPEG blockiness metrics, applied to
the residual field r = pred - ref instead of the image:

  [1] Wu & Yuen (1997), "A generalized block-edge impairment metric for
      video coding".  Metric = (boundary gradient) / (interior gradient),
      here the boundary/interior ratio.  We drop their perceptual masking
      weights (w == 1).
  [2] Wang, Bovik & Evans (2000), "Blind measurement of blocking artifacts
      in images" (ICIP).  Detects the grid without knowing its phase; we do
      the spatial-domain dual: fold by period P and take argmax over phase.
  [3] Wang, Sheikh & Bovik (2002), "No-reference perceptual quality
      assessment of JPEG compressed images".  Defines
        B = mean |d| across block boundaries   (their blockiness)
        A = mean |d| at the other P-1 offsets  (their activity)
      We report B/A (dimensionless) and B-A (in target units, e.g. meters),
      skipping their perceptual score fit, which is irrelevant here.

Everything is pooled over the whole evaluation set. Note that the argmax
phase selection of [2] biases the ratio above 1 even under the null, so the
number is only meaningful next to its sanity check: for a model with patch
size P the peak must land at offset P-1, which the caller verifies.
"""

import numpy as np
import torch
import torch.distributed as dist

BASE_PERIOD = 16  # accumulation resolution; each fold period divides it
EDGE_CROP = 8  # border pixels dropped; shifts bin phase (undone in result)
FOLD_PERIODS = (2, 4, 8, 16)  # candidate grid periods; must all divide BASE_PERIOD


def _per_offset(t, n):
    """Sum over batch and rows, then bin the last axis by offset mod BASE_PERIOD."""
    return t[..., :n].sum((0, 1)).reshape(-1, BASE_PERIOD).sum(0)


class BoundaryProfile:
    """Accumulates |diff| sums/counts by pixel offset mod BASE_PERIOD."""

    def __init__(self):
        # (2 axes, BASE_PERIOD), allocated on first update to inherit its device
        self._diff_sum, self._pair_count = None, None
        self._n_tiles = 0

    @torch.no_grad()
    def update(self, preds, refs):
        preds, refs = preds.detach().float(), refs.detach().float()
        if EDGE_CROP:
            preds = preds[:, EDGE_CROP:-EDGE_CROP, EDGE_CROP:-EDGE_CROP]
            refs = refs[:, EDGE_CROP:-EDGE_CROP, EDGE_CROP:-EDGE_CROP]
        residual, valid = preds - refs, refs > 0

        if self._diff_sum is None:
            self._diff_sum = torch.zeros(
                2, BASE_PERIOD, dtype=torch.float64, device=residual.device
            )
            self._pair_count = torch.zeros_like(self._diff_sum)

        axes = [(residual, valid), (residual.mT, valid.mT)]  # horizontal, vertical
        for axis, (field, mask) in enumerate(axes):
            # abs_diff(i,j) = |field(i,j+1) - field(i,j)|: the difference
            # signal of [1-3].  The diff between cropped columns j, j+1 lies
            # at true offset (j + EDGE_CROP) mod BASE_PERIOD; result() rolls
            # this back.
            abs_diff = (field[..., 1:] - field[..., :-1]).abs().double()
            valid_pair = (mask[..., 1:] & mask[..., :-1]).double()
            # Whole cycles only, so every offset bin sees equally many columns.
            n = (abs_diff.size(2) // BASE_PERIOD) * BASE_PERIOD
            self._diff_sum[axis] += _per_offset(abs_diff * valid_pair, n)
            self._pair_count[axis] += _per_offset(valid_pair, n)
        self._n_tiles += preds.size(0)

    def result(self):
        """Pooled boundary/interior ratio and excess per fold period.

        Returns None on non-zero ranks under DDP.
        """
        if self._diff_sum is None:  # this rank saw no tiles
            self._diff_sum = torch.zeros(
                2, BASE_PERIOD, dtype=torch.float64, device="cuda"
            )
            self._pair_count = torch.zeros_like(self._diff_sum)

        stats = torch.stack([self._diff_sum, self._pair_count])
        n_tiles = torch.tensor(self._n_tiles, dtype=torch.int64, device=stats.device)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(stats)
            dist.all_reduce(n_tiles)
            if dist.get_rank() != 0:
                return None
        diff_sum, pair_count = stats.cpu().numpy()

        # Undo the crop's phase shift: bin b -> true offset (b+EDGE_CROP)%BASE_PERIOD.
        diff_sum = np.roll(diff_sum, EDGE_CROP % BASE_PERIOD, -1)
        pair_count = np.roll(pair_count, EDGE_CROP % BASE_PERIOD, -1)

        # Pool horizontal + vertical, as in [3]'s (B_h + B_v)/2 combination
        # (count-weighted here).
        total_sum, total_count = diff_sum.sum(0), pair_count.sum(0)
        out = {
            "n_tiles": int(n_tiles),
            "profile": (total_sum / total_count).tolist(),
        }

        for period in FOLD_PERIODS:
            # Fold to this period: phase_mean[r] = E[|diff| at offset r mod
            # period], the cyclic average -- spatial-domain equivalent of the
            # harmonic peaks in [2].
            fold_sum = total_sum.reshape(-1, period).sum(0)
            fold_count = total_count.reshape(-1, period).sum(0)
            phase_mean = fold_sum / fold_count
            peak_offset = int(phase_mean.argmax())  # unknown phase -> argmax, cf. [2]
            boundary_mean = phase_mean[peak_offset]  # B, cf. [3]
            # A, cf. [3]: the mean over the other P-1 offsets
            interior_mean = (phase_mean.sum() - boundary_mean) / (period - 1)

            out[f"P{period}"] = {
                "peak_offset": peak_offset,
                # GBIM-style ratio, cf. [1]:
                "boundary_interior_ratio": float(boundary_mean / interior_mean),
                "boundary_excess": float(boundary_mean - interior_mean),  # target units
            }
        return out
