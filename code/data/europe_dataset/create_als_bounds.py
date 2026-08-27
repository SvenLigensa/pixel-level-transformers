"""Compute and store the spatial extent of the ALS dataset with 5km padding.

Reads all *_10x10.tif files from the ALS source directory, unions their
padded bounding boxes into a single geometry, and writes it to a JSON file
(WKT + CRS EPSG) so split_metadata.py can load it without rasterio.

Usage:
    uv run python code/data/europe_dataset/create_als_bounds.py \
        [--source /scratch/tmp/sligensa/datasets/open_canopy] \
        [--out code/data/europe_dataset/als_bounds.json]
"""

import argparse
import json
import os
from glob import glob

import rasterio
from shapely.geometry import box
from shapely.ops import unary_union

PADDING_M = 5000
DEFAULT_SOURCE = "/scratch/tmp/sligensa/datasets/open_canopy"
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "als_bounds.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    tif_files = sorted(glob(os.path.join(args.source, "*_10x10.tif")))
    if not tif_files:
        raise FileNotFoundError(f"No *_10x10.tif files found in {args.source}")
    print(f"Found {len(tif_files)} ALS tiles")

    geoms = []
    crs_epsg = None
    for path in tif_files:
        with rasterio.open(path) as src:
            epsg = src.crs.to_epsg()
            if crs_epsg is None:
                crs_epsg = epsg
            elif epsg != crs_epsg:
                raise ValueError(
                    f"{path}: CRS EPSG:{epsg} differs from expected EPSG:{crs_epsg}"
                )
            b = src.bounds
            geoms.append(
                box(
                    b.left - PADDING_M,
                    b.bottom - PADDING_M,
                    b.right + PADDING_M,
                    b.top + PADDING_M,
                )
            )

    union = unary_union(geoms)
    print(f"ALS union: {len(geoms)} tiles, area = {union.area / 1e6:.0f} km²")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"crs_epsg": crs_epsg, "geometry_wkt": union.wkt}, f)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
