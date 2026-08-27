#!/usr/bin/env python3
"""Create the OpenCanopy × GEDI × S-2 dataset.

Pipeline
--------
1. Load and filter GEDI shot data from feather files (cached on first run).
2. For each year, build per-month per-zone Sentinel-2 VRTs in EPSG:2154
   (one VRT per zone × month, skipped if already on disk).
3. For each ALS tile:
   a. Resample ALS LiDAR to 10 m via gdalwarp (max aggregation).
   b. Compute a 12-band S-2 median composite across all 12 monthly VRTs.
   c. Rasterise GEDI shot points onto the tile grid.

Outputs per ALS tile in OUTPUT_DIR:
  <name>_10x10.tif      — ALS height at 10 m
  <name>_10x10_s2.tif   — S-2 median composite, 12 bands, float32
  <name>_10x10_gedi.tif — band 1: rh98 × 100 (int16), band 2: granule_id

Usage
-----
  # All-in-one (small datasets / testing):
  uv run python code/data/als_dataset/create_dataset.py [--workers N] [--years 2021 2022 2023] [--debug]

  # SLURM job array (large datasets — two-step):
  uv run python code/data/als_dataset/create_dataset.py --setup [--years 2021 2022 2023] [--debug]
  uv run python code/data/als_dataset/create_dataset.py --tile-index N --years YEAR [--debug]
"""

import argparse
import logging
import os
import re
import shlex
import subprocess
import time
from glob import glob

# GDAL performance tuning — must be set before rasterio/GDAL initialises.
# EMPTY_DIR prevents readdir() on shared filesystem directories (huge win on NFS/Lustre).
os.environ.setdefault("GDAL_CACHEMAX", "512")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_PAM_ENABLED", "NO")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("VSI_CACHE_SIZE", "67108864")

import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.enums
import rasterio.transform
import rasterio.warp
import rasterio.windows
from joblib import Parallel, delayed
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
GEDI_GLOB = (
    "/cloud/wwu1/d_satdat/shared_satellite_data/gedi/2020/worldwide/"
    "merged_worldwide_tiles/3[0-2][UT][A-Z][A-Z].feather"
)
SENTINEL_ROOT = (
    "/cloud/wwu1/d_satdat/shared_satellite_data/raw_sentinel_data/"
    "worldwide_{year}_only_download/"
)
ALS_ROOT = (
    "/scratch/tmp/j_paul17/OpenCanooy/Open-Canopy/datasets/canopy_height/{year}/lidar"
)
WORK_DIR = "/scratch/tmp/sligensa/datasets/open_canopy"
OUTPUT_DIR = "/scratch/tmp/sligensa/datasets/open_canopy"
GEDI_CACHE = os.path.join(WORK_DIR, "concatted_gedi.feather")

# ── S-2 constants ─────────────────────────────────────────────────────────────
ZONES = ["T30", "T31", "T32"]
BANDS = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
]
BAND_RESOLUTION = {
    "B01": "60m",
    "B02": "10m",
    "B03": "10m",
    "B04": "10m",
    "B05": "20m",
    "B06": "20m",
    "B07": "20m",
    "B08": "10m",
    "B8A": "20m",
    "B09": "60m",
    "B11": "20m",
    "B12": "20m",
}
# Sentinel-2 tile folder names look like T31TCJ (UTM zone + grid square)
TILE_PATTERN = re.compile(r"T3[0-2][UT][A-Z]{2}")
ZONE_CRS = {"T30": "EPSG:32630", "T31": "EPSG:32631", "T32": "EPSG:32632"}

# Prefix for all GDAL subprocess calls on PALMA
GDAL_ENV = (
    "module load palma/2023b foss/2023b OpenSSL/1.1 OpenJPEG/2.5.0 Python/3.11.5 GDAL/3.9.0 && "
    "source /scratch/tmp/j_paul17/envs/gdal39/bin/activate && "
)


# ── Logging ───────────────────────────────────────────────────────────────────
def setup_logging(debug: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)-8s] %(threadName)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if debug:
        logging.getLogger("rasterio").setLevel(logging.WARNING)


# ── GDAL helpers ──────────────────────────────────────────────────────────────
def gdal_run(args: list[str]) -> None:
    """Run a GDAL command inside the PALMA module environment."""
    cmd = GDAL_ENV + " ".join(shlex.quote(a) for a in [args[0], "-q", *args[1:]])
    subprocess.run(cmd, check=True, shell=True, executable="/bin/bash")


def gdal_warp_10m(src: str, dst: str) -> None:
    """Resample *src* to 10 m using max aggregation, write to *dst*."""
    cmd = (
        f"{GDAL_ENV} gdalwarp -q -tr 10 10 -r max -tap "
        f"-co 'TILED=YES' -co 'COMPRESS=LZW' {shlex.quote(src)} {shlex.quote(dst)}"
    )
    subprocess.run(cmd, check=True, shell=True, executable="/bin/bash")


# ── GEDI loading ─────────────────────────────────────────────────────────────
def load_gedi() -> pd.DataFrame:
    """Load and filter GEDI shots, caching the result to a feather file."""
    log = logging.getLogger(__name__)

    if os.path.exists(GEDI_CACHE):
        log.info(f"Loading GEDI from cache ({GEDI_CACHE})")
        return pd.read_feather(GEDI_CACHE)

    files = glob(GEDI_GLOB)
    log.info(f"Loading GEDI from {len(files)} raw feather tiles...")

    def _load_one(path: str) -> pd.DataFrame:
        df = pd.read_feather(path)
        return df.query(
            "rh98 > 0 and rh98 < 150"
            " and beam >= 5"
            " and num_detectedmodes >= 1"
            " and quality_flag == 1"
            " and degrade_flag == 0"
            " and sensitivity >= 0.95"
        )[["rh98", "granule", "lon_lowestmode", "lat_lowestmode", "master_int"]]

    frames = Parallel(n_jobs=10, prefer="threads")(
        delayed(_load_one)(f) for f in tqdm(files, desc="GEDI tiles")
    )
    df = pd.concat(frames).reset_index(drop=True)
    del frames

    df["granule_id"] = df["granule"].astype("category").cat.codes

    tx = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    df["lon"], df["lat"] = tx.transform(
        df.lon_lowestmode.values, df.lat_lowestmode.values
    )

    os.makedirs(WORK_DIR, exist_ok=True)
    df.to_feather(GEDI_CACHE)
    log.info(f"Cached {len(df):,} GEDI shots to {GEDI_CACHE}")
    return df


# ── Sentinel-2 VRT building ───────────────────────────────────────────────────
def _build_scene_vrt(folder: str, temp_dir: str) -> str | None:
    """Stack all 12 S-2 bands for one scene folder into a single VRT."""
    log = logging.getLogger(__name__)
    name = os.path.basename(folder)
    out = os.path.join(temp_dir, f"{name}_stack.vrt")
    if os.path.exists(out):
        return out

    band_files = []
    for band in BANDS:
        jp2 = os.path.join(folder, f"{name}_{band}_{BAND_RESOLUTION[band]}.jp2")
        if not os.path.exists(jp2):
            log.warning(f"Missing band {band} for scene {name} — skipping scene")
            return None
        band_files.append(jp2)

    gdal_run(["gdalbuildvrt", "-overwrite", "-separate", out, *band_files])
    return out


def build_monthly_vrts(year: int) -> dict[tuple[str, int], str]:
    """Build per-zone per-month S-2 VRTs for *year*, warped to EPSG:2154.

    Returns {(zone, month): vrt_path} for all successfully built VRTs.
    Existing VRTs are reused without rebuilding.
    """
    log = logging.getLogger(__name__)
    sentinel_path = SENTINEL_ROOT.format(year=year)
    temp_dir = os.path.join(WORK_DIR, "tmp_tile_vrts")
    os.makedirs(temp_dir, exist_ok=True)

    vrts: dict[tuple[str, int], str] = {}

    for zone in ZONES:
        for month in range(1, 13):
            out_vrt = os.path.join(WORK_DIR, f"S2_{zone}_{year}_{month:02d}_2154.vrt")
            if os.path.exists(out_vrt):
                vrts[(zone, month)] = out_vrt
                log.debug(f"VRT exists: S2_{zone}_{year}_{month:02d}")
                continue

            month_str = f"{year}{month:02d}"
            folders = [
                p
                for p in glob(os.path.join(sentinel_path, zone + "*", f"*{month_str}*"))
                if TILE_PATTERN.fullmatch(os.path.basename(os.path.dirname(p)))
            ]

            if not folders:
                log.debug(f"No scenes for zone {zone}, {year}-{month:02d}")
                continue

            log.info(
                f"Building VRT: zone {zone}, {year}-{month:02d} ({len(folders)} scenes)"
            )

            scene_vrts = Parallel(n_jobs=10, prefer="threads")(
                delayed(_build_scene_vrt)(f, temp_dir) for f in folders
            )
            scene_vrts = [v for v in scene_vrts if v]
            if not scene_vrts:
                log.warning(f"No complete scenes for zone {zone}, {year}-{month:02d}")
                continue

            source_vrt = os.path.join(
                WORK_DIR, f"S2_{zone}_{year}_{month:02d}_source.vrt"
            )
            gdal_run(["gdalbuildvrt", "-overwrite", source_vrt, *scene_vrts])
            gdal_run(
                [
                    "gdalwarp",
                    "-of",
                    "VRT",
                    "-t_srs",
                    "EPSG:2154",
                    "-tr",
                    "10",
                    "10",
                    "-tap",
                    "-r",
                    "nearest",
                    source_vrt,
                    out_vrt,
                ]
            )
            vrts[(zone, month)] = out_vrt

    log.info(f"Year {year}: {len(vrts)} monthly VRTs available across {ZONES}")
    return vrts


# ── S-2 two-phase I/O + compute ──────────────────────────────────────────────
def read_all_s2_windows(
    tile_infos: list[tuple],
    vrts: dict[tuple[str, int], str],
    zone_bounds: dict,
    year: int,
) -> list[dict[str, list[np.ndarray]]]:
    """Phase 1: read S-2 windows for ALL tiles, one VRT open at a time.

    Reads from the **source** VRTs (native UTM) instead of the warped VRTs
    (EPSG:2154).  This lets GDAL use the spatial index directly — non-overlapping
    tiles resolve to zero in milliseconds instead of minutes.  The small per-tile
    arrays are then reprojected to Lambert-93 in Python.

    Returns per-tile list of ``{zone: [monthly_array, ...]}``.
    """
    log = logging.getLogger(__name__)
    n_bands = len(BANDS)
    n_tiles = len(tile_infos)

    tile_s2: list[dict[str, list[np.ndarray]]] = [{} for _ in range(n_tiles)]
    tile_zone_skip: set[tuple[int, str]] = set()

    with rasterio.Env():
        for zone in ZONES:
            zb = zone_bounds.get(zone)
            utm_crs = ZONE_CRS[zone]

            overlapping = [
                i
                for i, (bounds, h, w) in enumerate(tile_infos)
                if not zb
                or not (
                    bounds.right <= zb.left
                    or bounds.left >= zb.right
                    or bounds.top <= zb.bottom
                    or bounds.bottom >= zb.top
                )
            ]
            if not overlapping:
                log.info(f"Zone {zone}: no tiles overlap — skipping")
                continue

            # Pre-transform tile bounds to UTM and snap to 10 m grid with buffer
            tile_utm: dict[int, tuple[float, float, float, float]] = {}
            tile_dst_tf: dict[int, rasterio.transform.Affine] = {}
            for i in overlapping:
                bounds, h, w = tile_infos[i]
                raw = rasterio.warp.transform_bounds(
                    "EPSG:2154",
                    utm_crs,
                    bounds.left,
                    bounds.bottom,
                    bounds.right,
                    bounds.top,
                )
                tile_utm[i] = (
                    np.floor(raw[0] / 10) * 10 - 100,
                    np.floor(raw[1] / 10) * 10 - 100,
                    np.ceil(raw[2] / 10) * 10 + 100,
                    np.ceil(raw[3] / 10) * 10 + 100,
                )
                tile_dst_tf[i] = rasterio.transform.from_bounds(
                    bounds.left,
                    bounds.bottom,
                    bounds.right,
                    bounds.top,
                    w,
                    h,
                )

            log.info(f"Zone {zone}: reading S-2 for {len(overlapping)} tiles")

            for month in range(1, 13):
                source_path = os.path.join(
                    WORK_DIR, f"S2_{zone}_{year}_{month:02d}_source.vrt"
                )
                if not os.path.exists(source_path):
                    continue

                t0 = time.monotonic()
                reads = 0

                with rasterio.open(source_path) as ds:
                    for i in overlapping:
                        if (i, zone) in tile_zone_skip:
                            continue

                        bounds, h, w = tile_infos[i]
                        ul, ub, ur, ut = tile_utm[i]
                        win_w = int((ur - ul) / 10)
                        win_h = int((ut - ub) / 10)

                        vrt_window = rasterio.windows.from_bounds(
                            ul,
                            ub,
                            ur,
                            ut,
                            transform=ds.transform,
                        )
                        src_data = ds.read(
                            window=vrt_window,
                            out_shape=(n_bands, win_h, win_w),
                            resampling=rasterio.enums.Resampling.nearest,
                            boundless=True,
                        ).astype(np.float32)
                        reads += 1

                        # Quick all-zero check before reprojection
                        if np.all(src_data == 0):
                            if zone not in tile_s2[i]:
                                tile_zone_skip.add((i, zone))
                                log.debug(
                                    f"Tile {i}, zone {zone}: 0% in UTM — "
                                    f"skipping zone"
                                )
                            continue

                        # Reproject small array from UTM to Lambert-93
                        data = np.zeros((n_bands, h, w), dtype=np.float32)
                        src_tf = rasterio.transform.from_bounds(
                            ul,
                            ub,
                            ur,
                            ut,
                            win_w,
                            win_h,
                        )
                        rasterio.warp.reproject(
                            source=src_data,
                            destination=data,
                            src_transform=src_tf,
                            src_crs=utm_crs,
                            dst_transform=tile_dst_tf[i],
                            dst_crs="EPSG:2154",
                            resampling=rasterio.enums.Resampling.nearest,
                        )
                        del src_data

                        nodata = np.all(data == 0, axis=0)
                        valid_frac = 1.0 - float(nodata.mean())

                        if valid_frac < 0.05:
                            if zone not in tile_s2[i]:
                                tile_zone_skip.add((i, zone))
                                log.debug(
                                    f"Tile {i}, zone {zone}: {valid_frac:.1%} "
                                    f"coverage — skipping zone"
                                )
                            continue

                        data[:, nodata] = np.nan
                        tile_s2[i].setdefault(zone, []).append(data)

                log.info(
                    f"  {zone} {year}-{month:02d}: {reads} tile reads "
                    f"in {time.monotonic() - t0:.1f}s"
                )

    return tile_s2


def compute_tile_composite(
    monthly_by_zone: dict[str, list[np.ndarray]],
    h: int,
    w: int,
) -> np.ndarray:
    """Phase 2: compute 12-band median composite from cached per-zone monthly data."""
    log = logging.getLogger(__name__)
    n_bands = len(BANDS)

    zone_composites = []
    for zone, monthly in monthly_by_zone.items():
        if not monthly:
            continue
        stack = np.stack(monthly, axis=0)
        composite = np.nanmedian(stack, axis=0).astype(np.float32)
        del stack
        zone_composites.append(composite)

    if not zone_composites:
        return np.zeros((n_bands, h, w), dtype=np.float32)

    merged = np.nanmean(np.stack(zone_composites, axis=0), axis=0)
    result = np.nan_to_num(merged, nan=0.0).astype(np.float32)

    total_coverage = float((result[0] != 0).mean())
    log.info(
        f"S-2 composite: {total_coverage:.1%} coverage from {len(zone_composites)} zone(s)"
    )
    return result


# ── GEDI rasterisation ────────────────────────────────────────────────────────
def rasterize_gedi(
    gedi_year_df: pd.DataFrame,
    als_ds: rasterio.DatasetReader,
) -> np.ndarray:
    """Rasterise pre-filtered GEDI shots onto the ALS tile grid.

    Returns (2, H, W) int16:
      band 1 — rh98 × 100 (canopy height in cm)
      band 2 — granule_id (categorical)
    """
    log = logging.getLogger(__name__)

    rows, cols = rasterio.transform.rowcol(
        als_ds.transform, gedi_year_df.lon, gedi_year_df.lat
    )
    h, w = als_ds.height, als_ds.width
    in_tile = gedi_year_df.assign(row=rows, col=cols).query(
        "row >= 0 and row < @h and col >= 0 and col < @w"
    )
    log.info(f"GEDI: {len(in_tile):,} shots within tile bounds")

    out = np.zeros((2, h, w), dtype=np.int16)
    out[0, in_tile.row, in_tile.col] = (
        (in_tile.rh98 * 100).clip(-32768, 32767).astype(np.int16)
    )
    out[1, in_tile.row, in_tile.col] = in_tile.granule_id.astype(np.int16)
    return out


# ── Per-tile finalisation (phase 2) ───────────────────────────────────────────
def finalize_tile(
    als_path: str,
    tile_info: tuple,
    tile_profile: dict,
    s2_data: dict[str, list[np.ndarray]],
    gedi_year_df: pd.DataFrame,
) -> None:
    """Compute S-2 composite, rasterise GEDI, and write all outputs for one tile."""
    log = logging.getLogger(__name__)
    name = os.path.basename(als_path).replace(".tif", "_10x10.tif")
    als_dst = os.path.join(OUTPUT_DIR, name)
    s2_dst = als_dst.replace(".tif", "_s2.tif")
    gedi_dst = als_dst.replace(".tif", "_gedi.tif")

    _, h, w = tile_info

    s2 = compute_tile_composite(s2_data, h, w)

    with rasterio.Env():
        with rasterio.open(als_dst) as als_ds:
            gedi = rasterize_gedi(gedi_year_df, als_ds)

        p = tile_profile.copy()
        p.update(compress="lzw")

        p_s2 = p.copy()
        p_s2.update(count=12, dtype=s2.dtype)
        with rasterio.open(s2_dst, "w", **p_s2) as dst:
            dst.write(s2)

        p_gedi = p.copy()
        p_gedi.update(count=2, dtype=np.int16)
        with rasterio.open(gedi_dst, "w", **p_gedi) as dst:
            dst.write(gedi)

    log.info(f"[DONE] {name}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build OpenCanopy dataset with monthly S-2 median composites."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 10)),
        help="Parallel workers for ALS tile processing (default: SLURM_CPUS_PER_TASK or 10)",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2021, 2022, 2023],
        metavar="YEAR",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable DEBUG-level logging"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: process only the first year and 1 ALS tile",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Setup mode: build VRTs, resample ALS, write tile lists.",
    )
    parser.add_argument(
        "--tile-index",
        type=int,
        default=None,
        metavar="N",
        help="Process only tile N from the tile list (for SLURM job arrays).",
    )
    args = parser.parse_args()

    setup_logging(debug=args.debug)
    log = logging.getLogger(__name__)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.test:
        log.info("TEST MODE: limiting to 1 year and 1 tile")

    log.info(f"Output directory : {OUTPUT_DIR}")
    log.info(f"Years            : {args.years}")
    log.info(f"Workers          : {args.workers}")

    gedi_df = load_gedi()

    for year in (args.years[:1] if args.test else args.years):
        log.info("=" * 60)
        log.info(f"Year {year}")
        log.info("=" * 60)

        # Build/reuse monthly VRTs for all zones
        vrts = build_monthly_vrts(year)

        # Discover ALS tiles for this year (sorted for stable tile-index mapping)
        als_files = sorted(
            f
            for f in glob(
                os.path.join(ALS_ROOT.format(year=year), "**", "*.tif"), recursive=True
            )
            if not f.endswith("_10x10.tif")
        )
        log.info(f"Found {len(als_files)} raw ALS tiles for {year}")

        # ── Setup mode: resample ALS and write tile list, then move on ────────
        if args.setup:
            tile_list_path = os.path.join(WORK_DIR, f"tile_list_{year}.txt")
            with open(tile_list_path, "w") as f:
                for path in als_files:
                    f.write(path + "\n")
            log.info(f"Wrote {len(als_files)} tiles to {tile_list_path}")

            log.info("Resampling ALS tiles to 10 m...")
            for als_path in als_files:
                name = os.path.basename(als_path).replace(".tif", "_10x10.tif")
                als_10x10 = os.path.join(OUTPUT_DIR, name)
                if not os.path.exists(als_10x10):
                    log.info(f"  Resampling {os.path.basename(als_path)}")
                    gdal_warp_10m(als_path, als_10x10)
            continue

        # ── Determine which tiles to process ──────────────────────────────────
        if args.tile_index is not None:
            tile_list_path = os.path.join(WORK_DIR, f"tile_list_{year}.txt")
            with open(tile_list_path) as f:
                tile_list = [line.strip() for line in f if line.strip()]
            if args.tile_index >= len(tile_list):
                log.info(
                    f"Tile index {args.tile_index} out of range "
                    f"({len(tile_list)} tiles) — skipping year"
                )
                continue
            candidates = [tile_list[args.tile_index]]
        else:
            candidates = als_files

        pending = [
            f
            for f in candidates
            if not os.path.exists(
                os.path.join(
                    OUTPUT_DIR, os.path.basename(f.replace(".tif", "_10x10_s2.tif"))
                )
            )
        ]
        log.info(
            f"{len(pending)} tiles need processing, {len(candidates) - len(pending)} already done"
        )

        if not pending:
            continue

        if args.test:
            pending = pending[:1]
            log.info(
                f"TEST MODE: restricting to 1 tile: {os.path.basename(pending[0])}"
            )

        # Pre-compute zone spatial bounds for fast overlap filtering
        zone_bounds: dict = {}
        for zone in ZONES:
            zone_keys = [k for k in vrts if k[0] == zone]
            if zone_keys:
                with rasterio.open(vrts[zone_keys[0]]) as ds:
                    zone_bounds[zone] = ds.bounds
        log.info(f"Zone bounds loaded for: {list(zone_bounds.keys())}")

        # Pre-filter GEDI to this year
        epoch = pd.Timestamp(year=2018, month=1, day=1)
        t_start = int((pd.Timestamp(year=year, month=1, day=1) - epoch).total_seconds())
        t_end = int(
            (pd.Timestamp(year=year + 1, month=1, day=1) - epoch).total_seconds()
        )
        gedi_year = gedi_df.query("master_int > @t_start and master_int < @t_end")
        log.info(f"GEDI {year}: {len(gedi_year):,} shots")

        # ── Phase 0: Resample ALS tiles to 10 m ──────────────────────────────
        log.info("Phase 0: Resampling ALS tiles to 10 m...")
        for als_path in pending:
            name = os.path.basename(als_path).replace(".tif", "_10x10.tif")
            als_10x10 = os.path.join(OUTPUT_DIR, name)
            if not os.path.exists(als_10x10):
                log.info(f"  Resampling {os.path.basename(als_path)}")
                gdal_warp_10m(als_path, als_10x10)

        # Collect tile bounds and profiles (needed for both phases)
        tile_infos: list[tuple] = []
        tile_profiles: list[dict] = []
        for als_path in pending:
            name = os.path.basename(als_path).replace(".tif", "_10x10.tif")
            with rasterio.open(os.path.join(OUTPUT_DIR, name)) as ds:
                tile_infos.append((ds.bounds, ds.height, ds.width))
                tile_profiles.append(ds.profile.copy())

        # ── Phase 1: Read S-2 data (I/O bound — sequential, one VRT at a time)
        log.info(
            f"Phase 1: Reading S-2 data — {len(pending)} tiles × "
            f"up to {len(vrts)} VRTs..."
        )
        t0 = time.monotonic()
        all_s2 = read_all_s2_windows(tile_infos, vrts, zone_bounds, year)
        log.info(f"Phase 1 complete in {time.monotonic() - t0:.0f}s")

        # ── Phase 2: Compute + GEDI + write (CPU bound — all workers) ─────────
        log.info(f"Phase 2: Computing composites with {args.workers} workers...")
        Parallel(n_jobs=args.workers, prefer="threads")(
            delayed(finalize_tile)(
                pending[i],
                tile_infos[i],
                tile_profiles[i],
                all_s2[i],
                gedi_year,
            )
            for i in range(len(pending))
        )

    log.info("All years complete.")


if __name__ == "__main__":
    main()
