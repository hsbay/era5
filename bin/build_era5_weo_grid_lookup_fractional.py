#!/usr/bin/env python3
"""
build_era5_weo_grid_lookup_fractional.py

Build a fractional ERA5 0.25-degree grid-cell -> WEO parent-region lookup.

Each ERA5 cell is represented as its actual 0.25 x 0.25 degree polygon.
Its LAND overlap with each WEO region is computed, so a coastal/border cell can
contribute fractionally to multiple regions.

Output columns:
    latitude
    longitude
    weo_region
    overlap_fraction_of_cell
    land_fraction_of_cell

Important:
- This does NOT invent sub-grid weather. ERA5 still has 0.25-degree resolution.
- It DOES avoid center-point classification errors at coastlines/borders.
- Ocean-only cells are omitted.
- Fractions are geometric in lon/lat degrees; for 0.25-degree cells and this use,
  latitude-area distortion is handled later by cosine(latitude) area weighting
  in the reducer.

Output:
    config/era5-grid-weo-region-025-fractional.csv.gz
    config/era5-grid-weo-region-025-fractional-audit.csv
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from netCDF4 import Dataset

try:
    import geopandas as gpd
    from shapely.geometry import box
except ImportError as e:
    raise SystemExit(
        "Missing geography dependencies.\n"
        "Run:\n"
        "  pip install geopandas shapely pyogrio\n"
        "Then rerun.\n"
        f"Original error: {e}"
    )

NE_URL = (
    "https://naturalearth.s3.amazonaws.com/"
    "50m_cultural/ne_50m_admin_0_countries.zip"
)

WEO_REGIONS = [
    "North America",
    "Central and South America",
    "Europe",
    "Africa",
    "Middle East",
    "Eurasia",
    "Asia Pacific",
]

NORTH_AMERICA = {"CAN", "MEX", "USA"}
EURASIA = {"ARM", "AZE", "GEO", "KAZ", "KGZ", "RUS", "TJK", "TKM", "UZB"}
MIDDLE_EAST = {
    "BHR", "IRN", "IRQ", "JOR", "KWT", "LBN",
    "OMN", "QAT", "SAU", "SYR", "ARE", "YEM",
}
EUROPE_OVERRIDES = {"ISR", "TUR", "CYP"}
EXCLUDE_FROM_CS_AMERICA = {"GRL"}

CELL_DEG = 0.25
HALF = CELL_DEG / 2.0


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def norm_lon_180(x):
    x = np.asarray(x, dtype=np.float64)
    return ((x + 180.0) % 360.0) - 180.0


def download_natural_earth(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    shp = cache_dir / "ne_50m_admin_0_countries.shp"
    if shp.exists():
        return shp

    zpath = cache_dir / "ne_50m_admin_0_countries.zip"
    if not zpath.exists():
        print("Downloading Natural Earth 1:50m country polygons...")
        r = requests.get(NE_URL, timeout=120)
        r.raise_for_status()
        zpath.write_bytes(r.content)

    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(cache_dir)

    require(shp.exists(), f"Missing Natural Earth shapefile after extraction: {shp}")
    return shp


def choose_code(row):
    for col in ("ADM0_A3", "ISO_A3", "SOV_A3"):
        if col in row and pd.notna(row[col]):
            v = str(row[col]).strip().upper()
            if len(v) == 3 and v != "-99":
                return v
    return None


def weo_region_for_country(code, continent):
    code = (code or "").upper()
    continent = str(continent or "")

    if code in NORTH_AMERICA:
        return "North America"
    if code in EURASIA:
        return "Eurasia"
    if code in MIDDLE_EAST:
        return "Middle East"
    if code in EUROPE_OVERRIDES:
        return "Europe"
    if continent == "Europe":
        return "Europe"
    if continent == "Africa":
        return "Africa"
    if continent == "South America":
        return "Central and South America"
    if continent == "North America":
        if code in EXCLUDE_FROM_CS_AMERICA:
            return None
        return "Central and South America"
    if continent in {"Asia", "Oceania"}:
        return "Asia Pacific"
    return None


def prepare_regions(shp: Path):
    gdf = gpd.read_file(shp).to_crs("EPSG:4326")
    continent_col = "CONTINENT" if "CONTINENT" in gdf.columns else "continent"

    rows = []
    for _, row in gdf.iterrows():
        code = choose_code(row)
        continent = row.get(continent_col, "")
        region = weo_region_for_country(code, continent)
        if region in WEO_REGIONS and row.geometry is not None and not row.geometry.is_empty:
            rows.append((region, row.geometry))

    out = gpd.GeoDataFrame(rows, columns=["weo_region", "geometry"], crs="EPSG:4326")
    require(len(out) > 0, "No countries assigned to WEO regions")
    return out.dissolve(by="weo_region", as_index=False)


def find_wind_file(raw_dir: Path):
    hits = sorted(raw_dir.glob("*100u*.nc"))
    require(hits, f"No 100u ERA5 file found in {raw_dir}")
    return hits[0]


def read_grid(path: Path):
    with Dataset(path) as ds:
        lat_name = "latitude" if "latitude" in ds.variables else "lat"
        lon_name = "longitude" if "longitude" in ds.variables else "lon"
        lat = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lon = norm_lon_180(np.asarray(ds.variables[lon_name][:], dtype=np.float64))
    return lat, lon


def make_cell_polygon(lat, lon):
    # Clamp polar cells to valid latitude.
    south = max(-90.0, lat - HALF)
    north = min(90.0, lat + HALF)
    west = lon - HALF
    east = lon + HALF

    # Avoid antimeridian complexity by splitting crossing cells.
    if west < -180.0:
        from shapely.ops import unary_union
        return unary_union([
            box(west + 360.0, south, 180.0, north),
            box(-180.0, south, east, north),
        ])
    if east > 180.0:
        from shapely.ops import unary_union
        return unary_union([
            box(west, south, 180.0, north),
            box(-180.0, south, east - 360.0, north),
        ])
    return box(west, south, east, north)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--chunk-lat",
        type=int,
        default=16,
        help="ERA5 latitude rows per overlay chunk",
    )
    args = ap.parse_args()

    root = args.root
    config = root / "config"
    cache = config / "natural_earth_cache"
    config.mkdir(parents=True, exist_ok=True)

    out_path = config / "era5-grid-weo-region-025-fractional.csv.gz"
    audit_path = config / "era5-grid-weo-region-025-fractional-audit.csv"

    wind_file = find_wind_file(root / "raw")
    print("ERA5 grid source:", wind_file)
    lat, lon = read_grid(wind_file)
    print("ERA5 grid:", len(lat), "x", len(lon))

    shp = download_natural_earth(cache)
    regions = prepare_regions(shp)

    pieces = []

    for y0 in range(0, len(lat), args.chunk_lat):
        y1 = min(y0 + args.chunk_lat, len(lat))
        records = []

        for la in lat[y0:y1]:
            for lo in lon:
                records.append((float(la), float(lo), make_cell_polygon(float(la), float(lo))))

        cells = gpd.GeoDataFrame(
            records,
            columns=["latitude", "longitude", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )
        cells["cell_area_deg2"] = cells.geometry.area

        # Only candidate intersections are materialized.
        inter = gpd.overlay(
            cells,
            regions[["weo_region", "geometry"]],
            how="intersection",
            keep_geom_type=False,
        )

        if not inter.empty:
            inter["intersection_area_deg2"] = inter.geometry.area
            inter["overlap_fraction_of_cell"] = (
                inter["intersection_area_deg2"] / inter["cell_area_deg2"]
            )

            grouped = (
                inter.groupby(["latitude", "longitude", "weo_region"], as_index=False)
                ["overlap_fraction_of_cell"]
                .sum()
            )

            land = (
                grouped.groupby(["latitude", "longitude"], as_index=False)
                ["overlap_fraction_of_cell"]
                .sum()
                .rename(columns={"overlap_fraction_of_cell": "land_fraction_of_cell"})
            )

            grouped = grouped.merge(land, on=["latitude", "longitude"], how="left")

            # Remove microscopic topology artifacts.
            grouped = grouped[grouped["overlap_fraction_of_cell"] > 1e-10].copy()
            pieces.append(grouped)

        print(
            f"lat rows {y0:3d}:{y1:3d} "
            f"fractional records={0 if inter.empty else len(inter):,}",
            flush=True,
        )

    require(pieces, "No land intersections found")

    lookup = pd.concat(pieces, ignore_index=True)
    lookup["latitude"] = lookup["latitude"].round(6)
    lookup["longitude"] = lookup["longitude"].round(6)

    # Numerical tolerance only; overlap cannot materially exceed full cell.
    bad = lookup["land_fraction_of_cell"] > 1.00001
    require(
        not bad.any(),
        "Some cell land fractions exceed 1.0 materially; inspect polygon overlay",
    )

    lookup["land_fraction_of_cell"] = lookup["land_fraction_of_cell"].clip(0.0, 1.0)
    lookup["overlap_fraction_of_cell"] = lookup["overlap_fraction_of_cell"].clip(0.0, 1.0)

    lookup = lookup.sort_values(
        ["latitude", "longitude", "weo_region"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    lookup.to_csv(out_path, index=False, compression="gzip", float_format="%.10f")

    audit = (
        lookup.groupby("weo_region")
        .agg(
            fractional_cell_equivalents=("overlap_fraction_of_cell", "sum"),
            lookup_records=("weo_region", "size"),
        )
        .reindex(WEO_REGIONS, fill_value=0)
        .reset_index()
    )
    audit.to_csv(audit_path, index=False, float_format="%.8f")

    print()
    print("=" * 72)
    print("FRACTIONAL WEO GRID LOOKUP COMPLETE")
    print("=" * 72)
    print("Lookup:", out_path)
    print("Audit: ", audit_path)
    print()
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
