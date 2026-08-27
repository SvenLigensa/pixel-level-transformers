"""Visualize als_bounds.json on an interactive Plotly map.

Usage:
    uv run python code/data/europe_dataset/visualize_als_bounds.py \
        [--bounds code/data/europe_dataset/als_bounds.json] \
        [--out als_bounds.html]
"""

import argparse
import json
import os

import plotly.graph_objects as go
import pyproj
from shapely.ops import transform
from shapely.wkt import loads as wkt_loads

DEFAULT_BOUNDS = os.path.join(os.path.dirname(__file__), "als_bounds.json")
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "als_bounds.html")


def _to_wgs84(geom, src_epsg: int):
    tx = pyproj.Transformer.from_crs(src_epsg, 4326, always_xy=True)
    return transform(tx.transform, geom)


def _polygon_traces(geom, name: str, color: str) -> list:
    """Return Scattergeo traces for a Polygon or MultiPolygon."""
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    traces = []
    for i, poly in enumerate(polys):
        xs, ys = poly.exterior.coords.xy
        traces.append(
            go.Scattergeo(
                lon=list(xs) + [xs[0]],
                lat=list(ys) + [ys[0]],
                mode="lines",
                fill="toself",
                fillcolor=color.replace(")", ", 0.25)").replace("rgb", "rgba"),
                line=dict(color=color, width=1.5),
                name=name if i == 0 else None,
                showlegend=(i == 0),
            )
        )
    return traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bounds", default=DEFAULT_BOUNDS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    with open(args.bounds) as f:
        data = json.load(f)

    geom = _to_wgs84(wkt_loads(data["geometry_wkt"]), data["crs_epsg"])
    n_polys = len(geom.geoms) if geom.geom_type == "MultiPolygon" else 1
    area_km2 = wkt_loads(data["geometry_wkt"]).area / 1e6
    print(f"Geometry: {geom.geom_type}, {n_polys} part(s), area ≈ {area_km2:.0f} km²")

    fig = go.Figure()
    for trace in _polygon_traces(
        geom, f"ALS bounds +5 km ({n_polys} tiles)", "rgb(44, 160, 44)"
    ):
        fig.add_trace(trace)

    fig.update_geos(
        scope="europe",
        showland=True,
        landcolor="#ececec",
        showocean=True,
        oceancolor="#d0e8f5",
        showlakes=True,
        lakecolor="#d0e8f5",
        showcountries=True,
        countrycolor="#bbbbbb",
        showcoastlines=True,
        coastlinecolor="#999999",
        projection_type="mercator",
        lataxis_range=[34, 55],
        lonaxis_range=[-6, 12],
    )
    fig.update_layout(
        title=dict(text="ALS Dataset Bounds (+5 km padding)", x=0.5),
        height=700,
        margin=dict(l=0, r=0, t=50, b=0),
    )

    fig.write_html(args.out)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
