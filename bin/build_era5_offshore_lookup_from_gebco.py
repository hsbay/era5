#!/usr/bin/env python3
"""
build_era5_offshore_lookup_from_gebco.py

Build a fractional offshore-wind spatial eligibility lookup on the native ERA5
0.25-degree grid from a global GEBCO NetCDF grid plus the existing TPSS/WEO
fractional land-region lookup.

Purpose
-------
This script creates the spatial input needed by the offshore wind reducer.  It
DOES NOT read wind weather and DOES NOT claim that all eligible ocean area is
buildable.  It defines a technical-resource envelope from which later offshore
wind profiles can be sampled.

Default technical envelope
--------------------------
    distance from coast: 10 to 300 km
    water depth:         10 to 1000 m
    fixed-bottom tag:    10 to 60 m
    floating tag:        >60 to 1000 m

The 300 km outer boundary is an upper technical-resource boundary, not a lease
or project-distance assumption.  Depth eligibility is fractional inside each
ERA5-scale cell: GEBCO subpixels that fall inside the depth range contribute to
eligible area; other subpixels do not.

Regional assignment
-------------------
Eligible offshore ERA5 cells are assigned to the WEO parent region of the
nearest land cell in the existing fractional WEO lookup.  A second distance
check requires the offshore cell to be within the configured maximum distance
of mapped WEO land, which prevents Antarctica/unmapped coasts from being
silently assigned to a distant WEO region.

Coast distance
--------------
GEBCO is first reduced to a 0.05-degree land-fraction grid.  Coastal points are
identified on that intermediate grid and a spherical KD-tree is used to obtain
cell-centre distance to the nearest coast.  Typical geometric precision is a
few kilometres, appropriate for a 0.25-degree ERA5 stress-test abstraction.

GEBCO handling
--------------
GEBCO_2026 is a global 15-arc-second CF-compliant NetCDF-4 grid.  The script
streams it in 0.05-degree latitude bands (12 native GEBCO rows at a time), so it
never loads the global elevation array into RAM.

Outputs
-------
CSV.gz with one row per spatially eligible ERA5 grid point and columns including
region, coast distance, GEBCO-derived depth fractions, representative depth,
foundation-class fractions, and area weights.

Designed for a 2014-era 16 GB MacBook Pro: single process, bounded arrays, no
multiprocessing, and no full GEBCO raster copy in memory.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree


EARTH_RADIUS_KM = 6371.0088
WEO_REGIONS = [
    "North America",
    "Central and South America",
    "Europe",
    "Africa",
    "Middle East",
    "Eurasia",
    "Asia Pacific",
]


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def norm_lon_180(x):
    x = np.asarray(x, dtype=np.float64)
    return ((x + 180.0) % 360.0) - 180.0


def get_coord_var(nc: Dataset, candidates):
    for name in candidates:
        if name in nc.variables:
            return np.asarray(nc.variables[name][:], dtype=np.float64)
    raise RuntimeError(f"Missing coordinate variable; tried {candidates}")


def get_elevation_var(nc: Dataset):
    for name in ("elevation", "z", "Band1"):
        if name in nc.variables and getattr(nc.variables[name], "ndim", 0) == 2:
            return nc.variables[name]
    candidates = []
    for name, var in nc.variables.items():
        if getattr(var, "ndim", 0) == 2:
            candidates.append(name)
    require(len(candidates) == 1,
            f"Could not uniquely identify 2-D GEBCO elevation variable; found {candidates}")
    return nc.variables[candidates[0]]


def xyz_from_latlon(lat_deg, lon_deg):
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    c = np.cos(lat)
    return np.column_stack((c * np.cos(lon), c * np.sin(lon), np.sin(lat)))


def chord_to_km(chord):
    chord = np.asarray(chord, dtype=np.float64)
    # Unit-sphere chord d = 2 sin(theta/2).
    theta = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    return EARTH_RADIUS_KM * theta


def nearest_index(sorted_values, query_values):
    """Nearest indices for monotonically increasing sorted_values."""
    a = np.asarray(sorted_values, dtype=np.float64)
    q = np.asarray(query_values, dtype=np.float64)
    pos = np.searchsorted(a, q)
    pos = np.clip(pos, 1, len(a) - 1)
    left = a[pos - 1]
    right = a[pos]
    choose_right = np.abs(q - right) < np.abs(q - left)
    return pos - 1 + choose_right.astype(np.int64)


def reduce_gebco_to_005(
    gebco_path: Path,
    depth_min_m: float,
    depth_max_m: float,
    fixed_max_depth_m: float,
):
    """Stream GEBCO and aggregate exact 12x12 native blocks to 0.05 degrees."""
    print(f"Opening GEBCO: {gebco_path}")
    with Dataset(gebco_path) as nc:
        lat = get_coord_var(nc, ["lat", "latitude", "y"])
        lon = get_coord_var(nc, ["lon", "longitude", "x"])
        elev = get_elevation_var(nc)

        require(elev.shape == (len(lat), len(lon)),
                f"GEBCO elevation shape {elev.shape} != coordinates {(len(lat), len(lon))}")
        require(len(lat) % 12 == 0 and len(lon) % 12 == 0,
                f"GEBCO grid dimensions {len(lat)}x{len(lon)} are not divisible by 12")

        # GEBCO may be south->north or north->south.  Longitude should be monotonic.
        lat_desc = lat[0] > lat[-1]
        if lat_desc:
            lat_work = lat[::-1]
        else:
            lat_work = lat
        lon180 = norm_lon_180(lon)
        # GEBCO normally arrives -180..180. Require monotonic after normalization.
        lon_order = np.argsort(lon180)
        lon_sorted = lon180[lon_order]
        require(np.all(np.diff(lon_sorted) > 0), "GEBCO longitude coordinates are not unique/monotonic")

        nlat005 = len(lat) // 12
        nlon005 = len(lon) // 12
        lat005 = lat_work.reshape(nlat005, 12).mean(axis=1)
        lon005 = lon_sorted.reshape(nlon005, 12).mean(axis=1)

        land_frac = np.empty((nlat005, nlon005), dtype=np.float32)
        depth_eligible_frac = np.empty_like(land_frac)
        fixed_frac = np.empty_like(land_frac)
        floating_frac = np.empty_like(land_frac)
        eligible_depth_sum = np.empty((nlat005, nlon005), dtype=np.float32)

        print(
            f"GEBCO native {len(lat)}x{len(lon)} -> intermediate 0.05-degree "
            f"{nlat005}x{nlon005}; streaming 12 native latitude rows at a time"
        )

        for iy in range(nlat005):
            if iy % 100 == 0:
                print(f"  GEBCO latitude block {iy}/{nlat005}", flush=True)

            # Convert working ascending-lat block index back to file rows if needed.
            if lat_desc:
                file_start = len(lat) - (iy + 1) * 12
                raw = np.asarray(elev[file_start:file_start + 12, :], dtype=np.float32)[::-1, :]
            else:
                file_start = iy * 12
                raw = np.asarray(elev[file_start:file_start + 12, :], dtype=np.float32)

            raw = raw[:, lon_order]
            block = raw.reshape(12, nlon005, 12)
            valid = np.isfinite(block)
            nvalid = valid.sum(axis=(0, 2)).astype(np.float32)
            require(np.all(nvalid > 0), f"GEBCO block {iy}: zero-valid subcell encountered")

            land = valid & (block >= 0.0)
            depth = -block
            depth_ok = valid & (depth >= depth_min_m) & (depth <= depth_max_m)
            fixed = depth_ok & (depth <= fixed_max_depth_m)
            floating = depth_ok & (depth > fixed_max_depth_m)

            land_frac[iy] = land.sum(axis=(0, 2), dtype=np.int32) / nvalid
            depth_eligible_frac[iy] = depth_ok.sum(axis=(0, 2), dtype=np.int32) / nvalid
            fixed_frac[iy] = fixed.sum(axis=(0, 2), dtype=np.int32) / nvalid
            floating_frac[iy] = floating.sum(axis=(0, 2), dtype=np.int32) / nvalid
            eligible_depth_sum[iy] = np.where(depth_ok, depth, 0.0).sum(axis=(0, 2), dtype=np.float64).astype(np.float32)

    return lat005, lon005, land_frac, depth_eligible_frac, fixed_frac, floating_frac, eligible_depth_sum


def aggregate_005_to_025(lat005, lon005, depth_frac005, fixed_frac005, floating_frac005, depth_sum005):
    """Aggregate 0.05-degree products to exact 0.25-degree (5x5) bins."""
    require(len(lat005) % 5 == 0 and len(lon005) % 5 == 0,
            "0.05-degree intermediate dimensions not divisible by 5")
    nlat = len(lat005) // 5
    nlon = len(lon005) // 5
    lat025 = lat005.reshape(nlat, 5).mean(axis=1)
    lon025 = lon005.reshape(nlon, 5).mean(axis=1)

    def mean5(a):
        return a.reshape(nlat, 5, nlon, 5).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)

    depth_frac = mean5(depth_frac005)
    fixed_frac = mean5(fixed_frac005)
    floating_frac = mean5(floating_frac005)

    # depth_sum005 is sum of depth across 144 GEBCO pixels in each 0.05 cell.
    # Sum it over 5x5 blocks.  Exact eligible-pixel count in a 0.25 block is
    # depth_frac * 3600 because 60x60 native GEBCO pixels form 0.25 degrees.
    depth_sum025 = depth_sum005.reshape(nlat, 5, nlon, 5).sum(axis=(1, 3), dtype=np.float64)
    eligible_count025 = depth_frac.astype(np.float64) * 3600.0
    mean_depth = np.full((nlat, nlon), np.nan, dtype=np.float32)
    ok = eligible_count025 > 0
    mean_depth[ok] = (depth_sum025[ok] / eligible_count025[ok]).astype(np.float32)

    return lat025, lon025, depth_frac, fixed_frac, floating_frac, mean_depth


def make_coast_tree(lat005, lon005, land_frac005):
    """Build coast points from mixed cells and land/ocean transitions at 0.05 degrees."""
    land = land_frac005 >= 0.5
    ocean = ~land
    mixed = (land_frac005 > 0.0) & (land_frac005 < 1.0)
    neighbor_transition = (binary_dilation(land, iterations=1) & ocean) | (binary_dilation(ocean, iterations=1) & land)
    coast = mixed | neighbor_transition
    iy, ix = np.where(coast)
    require(len(iy) > 0, "No coastline points found in GEBCO intermediate grid")
    coast_xyz = xyz_from_latlon(lat005[iy], lon005[ix])
    print(f"Coast KD-tree points: {len(coast_xyz):,}")
    return cKDTree(coast_xyz)


def load_land_lookup(path: Path):
    df = pd.read_csv(path)
    need = {"latitude", "longitude", "weo_region", "overlap_fraction_of_cell"}
    require(need <= set(df.columns), f"Land lookup missing {sorted(need - set(df.columns))}")
    df = df[df["weo_region"].isin(WEO_REGIONS)].copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = norm_lon_180(pd.to_numeric(df["longitude"], errors="coerce"))
    df["overlap_fraction_of_cell"] = pd.to_numeric(df["overlap_fraction_of_cell"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "overlap_fraction_of_cell"])
    df = df[df["overlap_fraction_of_cell"] > 0].copy()

    # One WEO-region assignment per land-grid coordinate: choose the region with
    # the largest fractional overlap where a coastal/border cell has multiple rows.
    df = df.sort_values("overlap_fraction_of_cell", ascending=False).drop_duplicates(
        ["latitude", "longitude"], keep="first"
    )
    require(len(df) > 0, "No usable land cells in WEO lookup")
    xyz = xyz_from_latlon(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    return df.reset_index(drop=True), cKDTree(xyz)


def load_era5_grid(path: Path):
    with Dataset(path) as nc:
        lat = get_coord_var(nc, ["latitude", "lat"]).astype(np.float64)
        lon = get_coord_var(nc, ["longitude", "lon"]).astype(np.float64)
    lon180 = norm_lon_180(lon)
    return lat, lon180


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gebco", type=Path, required=True, help="GEBCO global NetCDF file")
    ap.add_argument("--era5-sample", type=Path, required=True,
                    help="Any one native ERA5 100m U or V NetCDF file; used only for the exact target grid")
    ap.add_argument("--land-lookup", type=Path, required=True,
                    help="Existing config/era5-grid-weo-region-025-fractional.csv.gz")
    ap.add_argument("--output", type=Path,
                    default=Path("config/era5-grid-weo-region-025-offshore-eligible.csv.gz"))
    ap.add_argument("--min-distance-km", type=float, default=10.0)
    ap.add_argument("--max-distance-km", type=float, default=300.0)
    ap.add_argument("--min-depth-m", type=float, default=10.0)
    ap.add_argument("--max-depth-m", type=float, default=1000.0)
    ap.add_argument("--fixed-max-depth-m", type=float, default=60.0)
    ap.add_argument("--query-chunk", type=int, default=100000,
                    help="KD-tree query chunk size; lower if memory constrained")
    args = ap.parse_args()

    require(args.gebco.exists(), f"Missing GEBCO file: {args.gebco}")
    require(args.era5_sample.exists(), f"Missing ERA5 sample: {args.era5_sample}")
    require(args.land_lookup.exists(), f"Missing land lookup: {args.land_lookup}")
    require(0 <= args.min_distance_km < args.max_distance_km, "Invalid distance limits")
    require(0 <= args.min_depth_m < args.fixed_max_depth_m < args.max_depth_m, "Invalid depth limits")

    lat005, lon005, land005, depth005, fixed005, floating005, depthsum005 = reduce_gebco_to_005(
        args.gebco, args.min_depth_m, args.max_depth_m, args.fixed_max_depth_m
    )
    coast_tree = make_coast_tree(lat005, lon005, land005)

    lat025, lon025, depth025, fixed025, floating025, mean_depth025 = aggregate_005_to_025(
        lat005, lon005, depth005, fixed005, floating005, depthsum005
    )

    print("Loading WEO land lookup and ERA5 target grid...")
    land_df, land_tree = load_land_lookup(args.land_lookup)
    era_lat, era_lon = load_era5_grid(args.era5_sample)

    # Flatten native ERA5 grid without creating large meshgrid copies.
    nlat, nlon = len(era_lat), len(era_lon)
    total = nlat * nlon
    flat_i = np.arange(total, dtype=np.int64)
    iy = flat_i // nlon
    ix = flat_i % nlon
    qlat = era_lat[iy]
    qlon = era_lon[ix]

    # Map each ERA5 point to the nearest GEBCO-derived 0.25-degree bin.
    lat_order = np.argsort(lat025)
    lon_order = np.argsort(lon025)
    lat025s = lat025[lat_order]
    lon025s = lon025[lon_order]
    jlat_s = nearest_index(lat025s, qlat)
    jlon_s = nearest_index(lon025s, qlon)
    jlat = lat_order[jlat_s]
    jlon = lon_order[jlon_s]

    depth_frac = depth025[jlat, jlon].astype(np.float64)
    fixed_frac = fixed025[jlat, jlon].astype(np.float64)
    floating_frac = floating025[jlat, jlon].astype(np.float64)
    mean_depth = mean_depth025[jlat, jlon].astype(np.float64)

    # Only points with some depth-eligible GEBCO subarea need distance queries.
    candidate = depth_frac > 0.0
    cand_idx = np.where(candidate)[0]
    print(f"Depth-eligible ERA5 points before distance screening: {len(cand_idx):,}")

    coast_km = np.full(total, np.nan, dtype=np.float32)
    weo_land_km = np.full(total, np.nan, dtype=np.float32)
    nearest_land_row = np.full(total, -1, dtype=np.int64)

    for start in range(0, len(cand_idx), args.query_chunk):
        stop = min(start + args.query_chunk, len(cand_idx))
        ids = cand_idx[start:stop]
        xyz = xyz_from_latlon(qlat[ids], qlon[ids])
        dc, _ = coast_tree.query(xyz, k=1, workers=1)
        dl, il = land_tree.query(xyz, k=1, workers=1)
        coast_km[ids] = chord_to_km(dc).astype(np.float32)
        weo_land_km[ids] = chord_to_km(dl).astype(np.float32)
        nearest_land_row[ids] = il.astype(np.int64)
        print(f"  distance queries {stop:,}/{len(cand_idx):,}", flush=True)

    dist_ok = (
        candidate
        & (coast_km >= args.min_distance_km)
        & (coast_km <= args.max_distance_km)
        & (weo_land_km <= args.max_distance_km)
    )
    out_idx = np.where(dist_ok)[0]
    require(len(out_idx) > 0, "No offshore cells survive depth/distance eligibility")

    land_regions = land_df["weo_region"].to_numpy(dtype=object)
    region = land_regions[nearest_land_row[out_idx]]
    require(set(region) <= set(WEO_REGIONS), f"Unexpected region assignment: {sorted(set(region)-set(WEO_REGIONS))}")

    lat_out = qlat[out_idx]
    lon_out = qlon[out_idx]
    coslat = np.cos(np.deg2rad(lat_out))
    dfrac = depth_frac[out_idx]
    ffrac = fixed_frac[out_idx]
    flfrac = floating_frac[out_idx]

    out = pd.DataFrame({
        "latitude": lat_out,
        "longitude": lon_out,
        "weo_region": region,
        "distance_to_coast_km": coast_km[out_idx].astype(np.float64),
        "distance_to_weo_land_km": weo_land_km[out_idx].astype(np.float64),
        "depth_eligible_fraction_of_cell": dfrac,
        "fixed_bottom_fraction_of_cell": ffrac,
        "floating_fraction_of_cell": flfrac,
        "mean_eligible_depth_m": mean_depth[out_idx],
        "cos_latitude_weight": coslat,
        "eligible_area_weight": coslat * dfrac,
        "fixed_bottom_area_weight": coslat * ffrac,
        "floating_area_weight": coslat * flfrac,
        "min_distance_km": args.min_distance_km,
        "max_distance_km": args.max_distance_km,
        "min_depth_m": args.min_depth_m,
        "max_depth_m": args.max_depth_m,
        "fixed_max_depth_m": args.fixed_max_depth_m,
    })

    # Foundation label describes the dominant eligible subarea in the ERA5 cell;
    # the fractional fixed/floating weights remain the authoritative fields.
    out["dominant_foundation_class"] = np.where(
        out["fixed_bottom_fraction_of_cell"] >= out["floating_fraction_of_cell"],
        "fixed-bottom", "floating"
    )

    out = out.sort_values(["weo_region", "latitude", "longitude"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, compression="gzip", float_format="%.8f")

    print()
    print("=" * 78)
    print("OFFSHORE ERA5 SPATIAL LOOKUP COMPLETE")
    print("=" * 78)
    print("Output:", args.output)
    print(f"Rows:   {len(out):,}")
    print()
    summary = out.groupby("weo_region").agg(
        cells=("latitude", "size"),
        eligible_area_weight=("eligible_area_weight", "sum"),
        fixed_weight=("fixed_bottom_area_weight", "sum"),
        floating_weight=("floating_area_weight", "sum"),
        min_coast_km=("distance_to_coast_km", "min"),
        max_coast_km=("distance_to_coast_km", "max"),
        mean_depth_m=("mean_eligible_depth_m", "mean"),
    )
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    print("NOTE: this is a technical resource envelope, not a project/lease map.")


if __name__ == "__main__":
    main()
