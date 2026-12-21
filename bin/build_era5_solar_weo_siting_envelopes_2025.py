#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import calendar
import sys

import numpy as np
import pandas as pd


YEAR = 2025
QMAX = 65535.0
TIME_CHUNK = 24
TOP100_TOL = 2.5e-5

WEO_REGIONS = [
    "North America",
    "Central and South America",
    "Europe",
    "Africa",
    "Middle East",
    "Eurasia",
    "Asia Pacific",
]

ENVELOPES = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def norm_lon(lon):
    lon = np.asarray(lon, dtype=np.float64)
    return ((lon + 180.0) % 360.0) - 180.0


def profile_name(region, pct):
    short = {
        "North America": "NA",
        "Central and South America": "CSA",
        "Europe": "EUR",
        "Africa": "AFR",
        "Middle East": "ME",
        "Eurasia": "EUA",
        "Asia Pacific": "AP",
    }[region]
    return f"{short}_top{pct:02d}"


def expected_hours(month):
    return calendar.monthrange(YEAR, month)[1] * 24


def load_and_validate_inputs(root):
    src = root / "processed_solar_weo"
    monthly = src / "monthly"
    index_path = src / "solar-land-cell-index.csv.gz"
    lookup_path = root / "config" / "era5-grid-weo-region-025-fractional.csv.gz"

    require(index_path.exists(), f"missing cell index: {index_path}")
    require(lookup_path.exists(), f"missing WEO lookup: {lookup_path}")

    index = pd.read_csv(index_path)
    need_index = {
        "cell_id", "grid_y", "grid_x", "latitude", "longitude",
        "land_fraction_of_cell",
    }
    require(need_index <= set(index.columns),
            f"cell index missing columns {sorted(need_index - set(index.columns))}")

    index = index.sort_values("cell_id").reset_index(drop=True)
    nland = len(index)
    require(nland > 0, "cell index is empty")
    require(np.array_equal(index["cell_id"].to_numpy(), np.arange(nland)),
            "cell_id must be contiguous 0..nland-1")

    month_arrays = {}
    month_hourly = {}
    for month in range(1, 13):
        ym = f"{YEAR}{month:02d}"
        ap = monthly / f"solar-land-cf-u16-{ym}.npy"
        hp = monthly / f"weo-solar-hourly-{ym}.csv"
        require(ap.exists(), f"missing monthly cell CF array: {ap}")
        require(hp.exists(), f"missing monthly regional hourly file: {hp}")

        arr = np.load(ap, mmap_mode="r")
        require(arr.ndim == 2, f"{ap}: expected 2-D array, got shape {arr.shape}")
        require(arr.dtype == np.uint16, f"{ap}: expected uint16, got {arr.dtype}")
        require(arr.shape[0] == expected_hours(month),
                f"{ap}: expected {expected_hours(month)} hours, got {arr.shape[0]}")
        require(arr.shape[1] == nland,
                f"{ap}: expected {nland} land cells, got {arr.shape[1]}")
        month_arrays[month] = ap
        month_hourly[month] = hp

    return index, lookup_path, month_arrays, month_hourly


def build_region_cell_weights(index, lookup_path):
    lookup = pd.read_csv(lookup_path)
    need = {"latitude", "longitude", "weo_region", "overlap_fraction_of_cell"}
    require(need <= set(lookup.columns),
            f"lookup missing columns {sorted(need - set(lookup.columns))}")
    require(set(lookup["weo_region"]).issubset(set(WEO_REGIONS)),
            "lookup contains unknown WEO region(s)")

    idx = index[["cell_id", "latitude", "longitude"]].copy()
    idx["lat_key"] = idx["latitude"].astype(float).round(6)
    idx["lon_key"] = norm_lon(idx["longitude"].astype(float)).round(6)

    lut = lookup[["latitude", "longitude", "weo_region", "overlap_fraction_of_cell"]].copy()
    lut["lat_key"] = lut["latitude"].astype(float).round(6)
    lut["lon_key"] = norm_lon(lut["longitude"].astype(float)).round(6)

    lut = lut.merge(
        idx[["cell_id", "lat_key", "lon_key"]],
        how="left", on=["lat_key", "lon_key"], validate="many_to_one",
    )
    require(not lut["cell_id"].isna().any(),
            f"{int(lut['cell_id'].isna().sum())} lookup rows did not match solar cell index")
    lut["cell_id"] = lut["cell_id"].astype(np.int32)

    # Same area weighting used by the reducer: fractional overlap * cos(latitude).
    lut["area_weight"] = (
        lut["overlap_fraction_of_cell"].astype(float)
        * np.cos(np.deg2rad(lut["latitude"].astype(float)))
    )

    grouped = (
        lut.groupby(["weo_region", "cell_id"], as_index=False)["area_weight"]
        .sum()
    )

    out = {}
    for region in WEO_REGIONS:
        sub = grouped[grouped["weo_region"] == region]
        ids = sub["cell_id"].to_numpy(dtype=np.int32)
        w = sub["area_weight"].to_numpy(dtype=np.float64)
        good = w > 0
        ids = ids[good]
        w = w[good]
        require(len(ids) > 0 and w.sum() > 0, f"zero area weight for {region}")
        out[region] = (ids, w)

    return out


def annual_cell_means(month_arrays, nland):
    total_q = np.zeros(nland, dtype=np.uint64)
    total_hours = 0

    for month in range(1, 13):
        path = month_arrays[month]
        arr = np.load(path, mmap_mode="r")
        print(f"Annual cell accumulation {YEAR}{month:02d}: {arr.shape[0]} h", flush=True)
        total_q += arr.sum(axis=0, dtype=np.uint64)
        total_hours += arr.shape[0]

    require(total_hours == 8760, f"expected 8760 hours, accumulated {total_hours}")
    mean_cf = total_q.astype(np.float64) / (QMAX * total_hours)
    require(np.all(np.isfinite(mean_cf)), "nonfinite annual cell CF")
    require(mean_cf.min() >= 0 and mean_cf.max() <= 1.0 + 1e-12,
            f"annual cell CF out of bounds: {mean_cf.min()}..{mean_cf.max()}")
    return mean_cf, total_hours


def build_envelope_weights(index, annual_cf, region_weights):
    nland = len(index)
    nprofiles = len(WEO_REGIONS) * len(ENVELOPES)
    dense = np.zeros((nprofiles, nland), dtype=np.float32)
    meta = []
    thresholds = []

    pi = 0
    for region in WEO_REGIONS:
        ids, base_w = region_weights[region]
        cf = annual_cf[ids]

        # Deterministic resource ranking: annual CF descending, then cell_id ascending.
        order = np.lexsort((ids, -cf))
        ids_s = ids[order]
        w_s = base_w[order]
        cf_s = cf[order]

        total_w = float(w_s.sum())
        cumulative = np.cumsum(w_s)

        for pct in ENVELOPES:
            frac = pct / 100.0
            target = total_w * frac
            sel_w = np.zeros_like(w_s, dtype=np.float64)

            if pct == 100:
                sel_w[:] = w_s
                boundary_i = len(w_s) - 1
                boundary_fraction = 1.0
            else:
                boundary_i = int(np.searchsorted(cumulative, target, side="left"))
                require(boundary_i < len(w_s), f"failed envelope boundary {region} top{pct}")
                if boundary_i > 0:
                    sel_w[:boundary_i] = w_s[:boundary_i]
                    before = float(cumulative[boundary_i - 1])
                else:
                    before = 0.0
                remaining = target - before
                boundary_fraction = remaining / float(w_s[boundary_i])
                boundary_fraction = min(1.0, max(0.0, boundary_fraction))
                sel_w[boundary_i] = w_s[boundary_i] * boundary_fraction

            selected_area = float(sel_w.sum())
            require(selected_area > 0, f"zero selected area for {region} top{pct}")

            # Store normalized profile weights for direct hourly matrix multiplication.
            dense[pi, ids_s] = (sel_w / selected_area).astype(np.float32)

            achieved = selected_area / total_w
            mean_resource_cf = float(np.dot(cf_s, sel_w) / selected_area)
            boundary_cf = float(cf_s[boundary_i])

            meta.append({
                "profile_index": pi,
                "profile": profile_name(region, pct),
                "weo_region": region,
                "envelope": f"top{pct:02d}",
                "target_area_fraction": frac,
            })
            thresholds.append({
                "weo_region": region,
                "envelope": f"top{pct:02d}",
                "target_area_fraction": frac,
                "achieved_area_fraction": achieved,
                "regional_area_weight": total_w,
                "selected_area_weight": selected_area,
                "annual_resource_mean_cf": mean_resource_cf,
                "minimum_included_cell_cf": boundary_cf,
                "boundary_cell_id": int(ids_s[boundary_i]),
                "boundary_cell_fraction": float(boundary_fraction),
                "candidate_cells": int(len(ids_s)),
                "fully_selected_cells": int(np.count_nonzero(sel_w == w_s)),
                "partially_selected_cells": int(np.count_nonzero((sel_w > 0) & (sel_w < w_s))),
            })
            pi += 1

    require(pi == nprofiles, f"expected {nprofiles} profiles, built {pi}")
    sums = dense.sum(axis=1, dtype=np.float64)
    require(np.allclose(sums, 1.0, atol=2e-6),
            f"profile weights not normalized: {sums.min()}..{sums.max()}")

    return dense, pd.DataFrame(meta), pd.DataFrame(thresholds)


def build_hourly_profiles(month_arrays, month_hourly, dense_weights, meta):
    all_frames = []
    audit_rows = []

    top100_by_region = {
        row.weo_region: int(row.profile_index)
        for row in meta.itertuples(index=False)
        if row.envelope == "top100"
    }

    profile_cols = meta.sort_values("profile_index")["profile"].tolist()

    for month in range(1, 13):
        ym = f"{YEAR}{month:02d}"
        arr = np.load(month_arrays[month], mmap_mode="r")
        source = pd.read_csv(month_hourly[month], parse_dates=["timestamp"])
        require(len(source) == arr.shape[0],
                f"{ym}: source hourly rows {len(source)} != array hours {arr.shape[0]}")
        require(set(WEO_REGIONS) <= set(source.columns),
                f"{ym}: source hourly missing WEO region columns")

        out = np.empty((arr.shape[0], dense_weights.shape[0]), dtype=np.float32)

        for t0 in range(0, arr.shape[0], TIME_CHUNK):
            t1 = min(t0 + TIME_CHUNK, arr.shape[0])
            # Decode only a small time slab, keeping RAM bounded.
            block = np.asarray(arr[t0:t1, :], dtype=np.float32)
            block /= np.float32(QMAX)
            out[t0:t1, :] = block @ dense_weights.T
            del block

        # Acceptance test: reconstructed all-land top100 must reproduce the
        # reducer's direct WEO aggregation within uint16 quantization tolerance.
        for region in WEO_REGIONS:
            pi = top100_by_region[region]
            ref = source[region].to_numpy(dtype=np.float64)
            got = out[:, pi].astype(np.float64)
            max_abs = float(np.max(np.abs(got - ref)))
            mean_abs = float(np.mean(np.abs(got - ref)))
            audit_rows.append({
                "year_month": ym,
                "weo_region": region,
                "top100_max_abs_diff_vs_reducer": max_abs,
                "top100_mean_abs_diff_vs_reducer": mean_abs,
                "acceptance_tolerance": TOP100_TOL,
                "pass": bool(max_abs <= TOP100_TOL),
            })
            require(
                max_abs <= TOP100_TOL,
                f"{ym} {region}: top100 reconstruction differs from reducer by "
                f"{max_abs:.8g} > tolerance {TOP100_TOL:.8g}",
            )

        frame = pd.DataFrame(out, columns=profile_cols)
        frame.insert(0, "timestamp", source["timestamp"].to_numpy())
        all_frames.append(frame)
        print(f"Hourly envelopes {ym}: complete", flush=True)

    hourly = pd.concat(all_frames, ignore_index=True)
    require(len(hourly) == 8760, f"expected 8760 annual hourly rows, got {len(hourly)}")
    require(not hourly["timestamp"].duplicated().any(), "duplicate hourly timestamps")

    return hourly, pd.DataFrame(audit_rows)


def write_outputs(root, index, annual_cf, dense_weights, meta, thresholds, hourly, audit):
    outdir = root / "processed_solar_weo_siting"
    outdir.mkdir(parents=True, exist_ok=True)

    thresholds_path = outdir / "siting-thresholds-2025.csv"
    hourly_path = outdir / "weo-solar-siting-hourly-2025.csv"
    annual_path = outdir / "weo-solar-siting-annual-2025.csv"
    audit_path = outdir / "weo-solar-siting-audit-2025.csv"
    cell_path = outdir / "weo-solar-cell-annual-2025.csv.gz"
    weights_path = outdir / "siting-envelope-weights-2025.npz"

    thresholds.to_csv(thresholds_path, index=False, float_format="%.10f")
    hourly.to_csv(hourly_path, index=False, float_format="%.8f")
    audit.to_csv(audit_path, index=False, float_format="%.10g")

    annual_rows = []
    for row in meta.itertuples(index=False):
        vals = hourly[row.profile].to_numpy(dtype=np.float64)
        annual_rows.append({
            "weo_region": row.weo_region,
            "envelope": row.envelope,
            "target_area_fraction": row.target_area_fraction,
            "annual_mean_cf": float(vals.mean()),
            "annual_min_hourly_cf": float(vals.min()),
            "annual_max_hourly_cf": float(vals.max()),
            "hours": len(vals),
        })
    annual = pd.DataFrame(annual_rows)
    annual.to_csv(annual_path, index=False, float_format="%.10f")

    cell = index[[
        "cell_id", "grid_y", "grid_x", "latitude", "longitude",
        "land_fraction_of_cell",
    ]].copy()
    cell["annual_mean_cf"] = annual_cf
    cell.to_csv(cell_path, index=False, compression="gzip", float_format="%.10f")

    # Exact normalized envelope weights are retained as a derived artifact so
    # later experiments do not depend on repeating the ranking step.
    np.savez_compressed(
        weights_path,
        weights=dense_weights,
        profiles=meta.sort_values("profile_index")["profile"].to_numpy(dtype="U16"),
    )

    print()
    print("WROTE:", thresholds_path)
    print("WROTE:", hourly_path)
    print("WROTE:", annual_path)
    print("WROTE:", audit_path)
    print("WROTE:", cell_path)
    print("WROTE:", weights_path)

    print()
    print("Annual solar siting mean CFs")
    pivot = annual.pivot(index="weo_region", columns="envelope", values="annual_mean_cf")
    pivot = pivot[[f"top{x:02d}" for x in ENVELOPES]]
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(pivot.to_string(float_format=lambda x: f"{x:.6f}"))

    max_diff = float(audit["top100_max_abs_diff_vs_reducer"].max())
    print()
    print(f"Top100 acceptance check: PASS; worst monthly/region max abs diff = {max_diff:.8g}")
    print(f"Tolerance: {TOP100_TOL:.8g}")
    print("Profiles:", len(meta), "=", len(WEO_REGIONS), "regions x", len(ENVELOPES), "envelopes")


def main():
    root = Path(__file__).resolve().parents[1]
    if len(sys.argv) == 2:
        root = Path(sys.argv[1]).expanduser().resolve()
    elif len(sys.argv) > 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} [ERA5_ROOT]")

    print("ERA5 root:", root)
    index, lookup_path, month_arrays, month_hourly = load_and_validate_inputs(root)
    print("Input validation: complete")
    print("Land cells:", len(index))

    region_weights = build_region_cell_weights(index, lookup_path)
    print("Fractional WEO geography: matched")

    annual_cf, total_hours = annual_cell_means(month_arrays, len(index))
    print(f"Annual native-cell CF field: complete ({total_hours} hours)")

    dense_weights, meta, thresholds = build_envelope_weights(
        index, annual_cf, region_weights
    )
    print(f"Siting envelopes: complete ({len(meta)} profiles)")

    hourly, audit = build_hourly_profiles(
        month_arrays, month_hourly, dense_weights, meta
    )
    print("Annual hourly envelope reconstruction: complete")

    write_outputs(
        root, index, annual_cf, dense_weights, meta, thresholds, hourly, audit
    )


if __name__ == "__main__":
    main()
