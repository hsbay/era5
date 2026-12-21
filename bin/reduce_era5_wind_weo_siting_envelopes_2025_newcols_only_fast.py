#!/usr/bin/env python3
"""
reduce_era5_wind_weo_siting_envelopes_2025_newcols_only_fast.py

FINAL RAW-WIND PRESERVATION PASS.

Purpose
-------
Use the already-computed native 0.25-degree annual cell wind-CF field to define
only the NEW resource-ranked siting envelopes (61-69 and 71-75) within each WEO region, then reread
the raw ERA5 100m U/V files ONCE to produce hourly regional wind-CF profiles for
all envelopes simultaneously.

This avoids choosing one arbitrary siting fraction before the build-rate test
and avoids another future ERA5 reread.

Inputs
------
1. raw/*.nc
   Existing monthly ERA5 100m U/V files.

2. config/era5-grid-weo-region-025-fractional.csv.gz
   Fractional native-cell -> WEO-region land overlap lookup.

3. processed_wind_weo/weo-wind-cell-annual-2025.csv.gz
   Native 0.25-degree annual mean wind CF created by the completed first pass.

Siting envelopes
----------------
Within EACH WEO region, cells are ranked by annual mean cell CF.  The script
constructs top-resource envelopes by fraction of cosine(latitude)-weighted
regional land-overlap area:

    top05, top10, top15, top20, top25, top30,
    top40, top50, top60, top70, top80, top90, top100

Boundary cells are fractionally included so the selected weighted area is as
close as possible to the requested fraction.

This is intentionally a RESOURCE/SITING ENVELOPE set, not a claim that future
wind capacity will occupy a particular percentage of regional land.

Hourly physics
--------------
For every native ERA5 cell and hour:

    speed = hypot(u100, v100)

Validated turbine curve:
    cut-in = 3 m/s
    rated  = 12 m/s
    cut-out = 25 m/s

The turbine curve is applied to each native cell BEFORE regional aggregation.

Regional hourly weighting for each siting envelope:

    cos(latitude)
      * WEO fractional land overlap
      * resource-envelope selection fraction

Outputs
-------
processed_wind_weo_siting/
    siting-thresholds-2025.csv
    monthly/weo-wind-siting-hourly-YYYYMM.csv
    weo-wind-siting-hourly-2025.csv
    weo-wind-siting-annual-2025.csv
    weo-wind-siting-audit-2025.csv

Checkpoint/resume
-----------------
Each completed month is written immediately.  On rerun, valid monthly
checkpoints are loaded and the corresponding raw month is skipped.

No raw ERA5 file is deleted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date


WEO_REGIONS = [
    "North America",
    "Central and South America",
    "Europe",
    "Africa",
    "Middle East",
    "Eurasia",
    "Asia Pacific",
]

REGION_CODE = {r: i for i, r in enumerate(WEO_REGIONS)}

SITING_PCTS = [61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75]

WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0

LAT_CHUNK_DEFAULT = 20


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def norm_lon_180(x):
    x = np.asarray(x, dtype=np.float64)
    return ((x + 180.0) % 360.0) - 180.0


def wind_capacity_factor(speed):
    speed = np.asarray(speed, dtype=np.float32)
    cf = np.zeros_like(speed, dtype=np.float32)

    ramp = (speed >= WIND_CUT_IN) & (speed < WIND_RATED)
    rated = (speed >= WIND_RATED) & (speed < WIND_CUT_OUT)

    denom = WIND_RATED**3 - WIND_CUT_IN**3
    cf[ramp] = (speed[ramp]**3 - WIND_CUT_IN**3) / denom
    cf[rated] = 1.0

    return np.clip(cf, 0.0, 1.0)


def get_coord_var(nc, candidates):
    for name in candidates:
        if name in nc.variables:
            return np.asarray(nc.variables[name][:])
    raise RuntimeError(f"Missing coordinate variable; tried {candidates}")


def get_data_var(nc, candidates):
    for name in candidates:
        if name in nc.variables:
            return nc.variables[name]

    possible = []
    skip = {
        "time", "latitude", "longitude", "lat", "lon",
        "utc_date", "quantization_info",
    }

    for name, var in nc.variables.items():
        if name not in skip and getattr(var, "ndim", 0) == 3:
            possible.append(name)

    require(
        len(possible) == 1,
        f"Could not uniquely identify 3-D data variable; candidates={possible}",
    )
    return nc.variables[possible[0]]


def read_times(nc):
    t = nc.variables["time"]
    dates = num2date(
        t[:],
        units=t.units,
        calendar=getattr(t, "calendar", "standard"),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return pd.DatetimeIndex(pd.to_datetime(list(dates), utc=True))


def discover_pairs(raw_dir: Path, year: int):
    pairs = []

    for month in range(1, 13):
        ym = f"{year}{month:02d}"

        u = sorted(raw_dir.glob(f"*100u*{ym}*.nc"))
        v = sorted(raw_dir.glob(f"*100v*{ym}*.nc"))

        require(len(u) == 1, f"{ym}: expected exactly one 100u file; found {u}")
        require(len(v) == 1, f"{ym}: expected exactly one 100v file; found {v}")

        pairs.append((ym, u[0], v[0]))

    return pairs


def load_lookup(path: Path):
    require(path.exists(), f"Missing fractional lookup: {path}")

    df = pd.read_csv(path)

    need = {
        "latitude",
        "longitude",
        "weo_region",
        "overlap_fraction_of_cell",
        "land_fraction_of_cell",
    }
    require(
        need <= set(df.columns),
        f"Fractional lookup missing columns: {sorted(need - set(df.columns))}",
    )

    bad_regions = sorted(set(df["weo_region"]) - set(WEO_REGIONS))
    require(not bad_regions, f"Unknown WEO regions in lookup: {bad_regions}")

    df = df.copy()
    df["latitude"] = df["latitude"].astype(float).round(6)
    df["longitude"] = norm_lon_180(df["longitude"].astype(float)).round(6)
    df["overlap_fraction_of_cell"] = (
        df["overlap_fraction_of_cell"].astype(float)
    )

    return df


def load_cell_annual(path: Path):
    require(path.exists(), f"Missing annual cell-CF file: {path}")

    df = pd.read_csv(path)

    need = {"latitude", "longitude", "mean_cell_cf", "valid_hours"}
    require(
        need <= set(df.columns),
        f"Annual cell file missing columns: {sorted(need - set(df.columns))}",
    )

    df = df.copy()
    df["latitude"] = df["latitude"].astype(float).round(6)
    df["longitude"] = norm_lon_180(df["longitude"].astype(float)).round(6)
    df["mean_cell_cf"] = pd.to_numeric(df["mean_cell_cf"], errors="coerce")

    require(df["mean_cell_cf"].notna().any(), "No finite annual cell CF values")

    return df


def make_siting_table(lookup, cells):
    merged = lookup.merge(
        cells[["latitude", "longitude", "mean_cell_cf", "valid_hours"]],
        on=["latitude", "longitude"],
        how="left",
        validate="many_to_one",
    )

    require(
        merged["mean_cell_cf"].notna().all(),
        "Some lookup cells are missing annual mean CF values",
    )

    merged["base_area_weight"] = (
        np.cos(np.deg2rad(merged["latitude"].astype(float)))
        * merged["overlap_fraction_of_cell"].astype(float)
    )

    require(
        (merged["base_area_weight"] >= 0).all(),
        "Negative base area weight encountered",
    )

    rows = []
    selected_parts = []

    for region in WEO_REGIONS:
        r = merged[merged["weo_region"] == region].copy()

        require(len(r) > 0, f"No cells for {region}")

        # Highest-resource cells first.
        r = r.sort_values(
            ["mean_cell_cf", "latitude", "longitude"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        total_area = float(r["base_area_weight"].sum())
        require(total_area > 0, f"Zero weighted area for {region}")

        cumulative_before = np.concatenate(
            ([0.0], np.cumsum(r["base_area_weight"].to_numpy()[:-1]))
        )

        for pct in SITING_PCTS:
            target = total_area * (pct / 100.0)

            w = r["base_area_weight"].to_numpy(dtype=np.float64)
            remaining = target - cumulative_before

            # Fraction of each ranked cell needed to reach exactly the target.
            select_fraction = np.clip(
                np.divide(
                    remaining,
                    w,
                    out=np.zeros_like(remaining, dtype=np.float64),
                    where=w > 0,
                ),
                0.0,
                1.0,
            )

            selected_weight = w * select_fraction
            selected_area = float(selected_weight.sum())

            require(
                np.isclose(selected_area, target, rtol=0, atol=max(1e-7, total_area * 1e-10)),
                f"{region} top{pct:02d}: selected area mismatch "
                f"{selected_area} vs {target}",
            )

            denom = selected_weight.sum()
            resource_mean = float(
                np.sum(selected_weight * r["mean_cell_cf"].to_numpy(dtype=np.float64))
                / denom
            )

            positive = select_fraction > 0
            threshold_cf = float(
                r.loc[positive, "mean_cell_cf"].min()
            )

            rows.append({
                "weo_region": region,
                "siting_pct": pct,
                "siting_label": f"top{pct:02d}",
                "regional_weighted_land_fraction": pct / 100.0,
                "selected_weighted_area": selected_area,
                "total_weighted_area": total_area,
                "resource_mean_cell_cf": resource_mean,
                "minimum_included_cell_cf": threshold_cf,
                "selected_lookup_rows": int(np.sum(positive)),
            })

            part = r.loc[
                positive,
                [
                    "latitude",
                    "longitude",
                    "weo_region",
                    "overlap_fraction_of_cell",
                    "mean_cell_cf",
                ],
            ].copy()

            part["siting_pct"] = pct
            part["selection_fraction"] = select_fraction[positive]
            part["effective_weight"] = selected_weight[positive]

            selected_parts.append(part)

    thresholds = pd.DataFrame(rows)
    selected = pd.concat(selected_parts, ignore_index=True)

    return thresholds, selected


def build_weight_cube(lat, lon, selected):
    """
    Return:
        weights[profile, lat, lon]
        profile_meta list[(region, pct, label)]
    """
    lon180 = norm_lon_180(lon)

    lat_key = {float(round(v, 6)): i for i, v in enumerate(lat)}
    lon_key = {float(round(v, 6)): i for i, v in enumerate(lon180)}

    profile_meta = []
    profile_index = {}

    for region in WEO_REGIONS:
        for pct in SITING_PCTS:
            label = f"{region}__top{pct:02d}"
            profile_index[(region, pct)] = len(profile_meta)
            profile_meta.append((region, pct, label))

    weights = np.zeros(
        (len(profile_meta), len(lat), len(lon)),
        dtype=np.float32,
    )

    missed = 0

    for row in selected.itertuples(index=False):
        iy = lat_key.get(float(round(row.latitude, 6)))
        ix = lon_key.get(float(round(row.longitude, 6)))

        if iy is None or ix is None:
            missed += 1
            continue

        pi = profile_index[(row.weo_region, int(row.siting_pct))]
        weights[pi, iy, ix] += float(row.effective_weight)

    require(missed == 0, f"{missed} selected siting rows did not match ERA5 grid")

    for pi, (_, _, label) in enumerate(profile_meta):
        require(weights[pi].sum() > 0, f"Zero total profile weight for {label}")

    return weights, profile_meta


def longest_true_run(mask):
    best = 0
    cur = 0

    for x in mask:
        if x:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0

    return best


def validate_month_checkpoint(path, expected_ym, profile_labels):
    try:
        df = pd.read_csv(path, parse_dates=["timestamp"])
    except Exception:
        return None

    need = ["timestamp"] + profile_labels
    if not all(c in df.columns for c in need):
        return None

    if len(df) == 0:
        return None

    ts = pd.DatetimeIndex(df["timestamp"])

    if not ts.is_monotonic_increasing or ts.has_duplicates:
        return None

    if not all(ts.strftime("%Y%m") == expected_ym):
        return None

    for c in profile_labels:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.isna().any():
            return None

    # Keep only the columns needed by this reducer. Existing checkpoints may
    # contain older envelope columns from a prior broader run.
    return df[need].copy()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--year", type=int, default=2025)

    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument("--lookup", type=Path, default=None)
    ap.add_argument("--cell-annual", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument(
        "--lat-chunk",
        type=int,
        default=LAT_CHUNK_DEFAULT,
        help="Latitude rows processed at once while reducing hourly ERA5; default 20. Lower values reduce peak memory/swap pressure.",
    )

    args = ap.parse_args()
    require(args.lat_chunk >= 1, "--lat-chunk must be >= 1")

    root = args.root
    print(f"Hourly ERA5 latitude chunk: {args.lat_chunk} rows")

    lookup_path = args.lookup or (
        root / "config" / "era5-grid-weo-region-025-fractional.csv.gz"
    )

    cell_annual_path = args.cell_annual or (
        root / "processed_wind_weo" / f"weo-wind-cell-annual-{args.year}.csv.gz"
    )

    outdir = args.outdir or (root / "processed_wind_weo_siting")
    monthly_dir = outdir / "monthly"

    outdir.mkdir(parents=True, exist_ok=True)
    monthly_dir.mkdir(parents=True, exist_ok=True)

    print("Loading fractional WEO lookup...")
    lookup = load_lookup(lookup_path)

    print("Loading annual native-cell wind CF field...")
    cells = load_cell_annual(cell_annual_path)

    print("Deriving resource-ranked siting envelopes...")
    thresholds, selected = make_siting_table(lookup, cells)

    thresholds_path = outdir / f"siting-thresholds-{args.year}.csv"
    thresholds.to_csv(thresholds_path, index=False, float_format="%.10f")

    print()
    print("Siting envelope summary:")
    print(
        thresholds[
            [
                "weo_region",
                "siting_label",
                "resource_mean_cell_cf",
                "minimum_included_cell_cf",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
    )

    # Support the project layout where wind NetCDFs live under raw/wind/.
    # Fall back to raw/ for backward compatibility with the original layout.
    wind_raw_dir = root / "raw" / "wind"
    if not wind_raw_dir.exists():
        wind_raw_dir = root / "raw"
    print(f"ERA5 wind NetCDF directory: {wind_raw_dir}")
    pairs = discover_pairs(wind_raw_dir, args.year)

    # Canonical native ERA5 grid.
    _, first_u, first_v = pairs[0]

    with Dataset(first_u) as uds, Dataset(first_v) as vds:
        lat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
        lon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)

        require(
            np.array_equal(
                lat,
                get_coord_var(vds, ["latitude", "lat"]).astype(np.float64),
            ),
            "Initial U/V latitude grids differ",
        )

        require(
            np.array_equal(
                lon,
                get_coord_var(vds, ["longitude", "lon"]).astype(np.float64),
            ),
            "Initial U/V longitude grids differ",
        )

    print()
    print("Building fixed siting-weight arrays...")
    weights, profile_meta = build_weight_cube(lat, lon, selected)

    profile_labels = [x[2] for x in profile_meta]

    print(
        f"{len(profile_labels)} profiles "
        f"({len(WEO_REGIONS)} regions x {len(SITING_PCTS)} siting envelopes)"
    )

    annual_months = []
    audit_rows = []

    for ym, u_path, v_path in pairs:
        month_path = monthly_dir / f"weo-wind-siting-hourly-{ym}.csv"

        cached = None
        if month_path.exists():
            cached = validate_month_checkpoint(
                month_path,
                ym,
                profile_labels,
            )

        if cached is not None:
            print()
            print("=" * 72)
            print("LOADING CHECKPOINT", ym)
            print("=" * 72)
            print(month_path)
            annual_months.append(cached)

            audit_rows.append({
                "year_month": ym,
                "hours": len(cached),
                "first_timestamp": str(cached["timestamp"].iloc[0]),
                "last_timestamp": str(cached["timestamp"].iloc[-1]),
                "source": "checkpoint",
                "u_file": str(u_path),
                "v_file": str(v_path),
            })

            continue

        print()
        print("=" * 72)
        print("PROCESSING", ym)
        print("=" * 72)

        with Dataset(u_path) as uds, Dataset(v_path) as vds:
            ulat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
            ulon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)
            vlat = get_coord_var(vds, ["latitude", "lat"]).astype(np.float64)
            vlon = get_coord_var(vds, ["longitude", "lon"]).astype(np.float64)

            require(np.array_equal(ulat, lat), f"{ym}: U latitude grid changed")
            require(np.array_equal(ulon, lon), f"{ym}: U longitude grid changed")
            require(np.array_equal(vlat, lat), f"{ym}: V latitude grid changed")
            require(np.array_equal(vlon, lon), f"{ym}: V longitude grid changed")

            tu = read_times(uds)
            tv = read_times(vds)

            require(tu.equals(tv), f"{ym}: U/V timestamps differ")

            uvar = get_data_var(uds, ["VAR_100U", "u100", "100u"])
            vvar = get_data_var(vds, ["VAR_100V", "v100", "100v"])

            require(uvar.shape == vvar.shape, f"{ym}: U/V data shapes differ")

            nt = len(tu)

            numer = np.zeros((len(profile_labels), nt), dtype=np.float64)
            denom = np.zeros((len(profile_labels), nt), dtype=np.float64)

            for y0 in range(0, len(lat), args.lat_chunk):
                y1 = min(y0 + args.lat_chunk, len(lat))

                chunk_weights = weights[:, y0:y1, :]

                if not np.any(chunk_weights > 0):
                    print(
                        f" latitude rows {y0}:{y1} -- "
                        f"no selected WEO siting land, skipped",
                        flush=True,
                    )
                    continue

                print(f" latitude rows {y0}:{y1}", flush=True)

                u = np.asarray(uvar[:, y0:y1, :], dtype=np.float32)
                v = np.asarray(vvar[:, y0:y1, :], dtype=np.float32)

                cf = wind_capacity_factor(np.hypot(u, v))

                del u, v

                valid = np.isfinite(cf)

                # Vectorized reduction across all regional/siting profiles at once.
                # Flatten spatial cells so BLAS/einsum can do one weighted reduction
                # instead of rescanning the entire hourly chunk once per profile.
                nt_chunk = cf.shape[0]
                cf2 = np.where(valid, cf, 0.0).reshape(nt_chunk, -1)
                valid2 = valid.reshape(nt_chunk, -1).astype(np.float32, copy=False)
                wflat = chunk_weights.reshape(len(profile_labels), -1).astype(np.float32, copy=False)

                # (time,cells) @ (cells,profiles) -> (time,profiles)
                numer += (cf2 @ wflat.T).T.astype(np.float64, copy=False)
                denom += (valid2 @ wflat.T).T.astype(np.float64, copy=False)

                del cf, cf2, valid2, wflat

        require(
            np.all(denom > 0),
            f"{ym}: one or more profile-hour denominators are zero",
        )

        month_cols = {"timestamp": tu.tz_convert(None)}

        for pi, label in enumerate(profile_labels):
            vals = numer[pi] / denom[pi]

            require(
                np.all(np.isfinite(vals)),
                f"{ym}: non-finite values in {label}",
            )

            month_cols[label] = vals

        # Build once to avoid pandas column-insertion fragmentation.
        month = pd.DataFrame(month_cols)

        # Monthly checkpoint written immediately and atomically enough for resume.
        tmp = month_path.with_suffix(".csv.tmp")
        month.to_csv(tmp, index=False, float_format="%.8f")
        tmp.replace(month_path)

        print("CHECKPOINT WROTE:", month_path)

        annual_months.append(month)

        audit_rows.append({
            "year_month": ym,
            "hours": nt,
            "first_timestamp": str(tu[0]),
            "last_timestamp": str(tu[-1]),
            "source": "raw",
            "u_file": str(u_path),
            "v_file": str(v_path),
        })

    # Concatenate full year.
    annual_hourly = pd.concat(annual_months, ignore_index=True)

    annual_hourly["timestamp"] = pd.to_datetime(
        annual_hourly["timestamp"],
        errors="raise",
    )

    expected = pd.date_range(
        f"{args.year}-01-01 00:00:00",
        f"{args.year}-12-31 23:00:00",
        freq="h",
    )

    actual = pd.DatetimeIndex(annual_hourly["timestamp"])

    require(
        actual.equals(expected),
        f"Annual chronology mismatch: got {len(actual)} timestamps; "
        f"expected {len(expected)}",
    )

    hourly_path = outdir / f"weo-wind-siting-hourly-{args.year}.csv"
    annual_hourly.to_csv(hourly_path, index=False, float_format="%.8f")

    # Annual statistics for every resource envelope.
    stats = []

    for region, pct, label in profile_meta:
        x = annual_hourly[label].to_numpy(dtype=np.float64)

        stats.append({
            "weo_region": region,
            "siting_pct": pct,
            "siting_label": f"top{pct:02d}",
            "profile_column": label,
            "mean_cf": float(x.mean()),
            "min_hourly_cf": float(x.min()),
            "p01_hourly_cf": float(np.quantile(x, 0.01)),
            "p05_hourly_cf": float(np.quantile(x, 0.05)),
            "p10_hourly_cf": float(np.quantile(x, 0.10)),
            "p50_hourly_cf": float(np.quantile(x, 0.50)),
            "p90_hourly_cf": float(np.quantile(x, 0.90)),
            "p95_hourly_cf": float(np.quantile(x, 0.95)),
            "p99_hourly_cf": float(np.quantile(x, 0.99)),
            "max_hourly_cf": float(x.max()),
            "hours_below_005": int(np.sum(x < 0.05)),
            "hours_below_010": int(np.sum(x < 0.10)),
            "hours_below_015": int(np.sum(x < 0.15)),
            "longest_run_below_010_hours": int(
                longest_true_run(x < 0.10)
            ),
        })

    annual_stats = pd.DataFrame(stats)

    annual_path = outdir / f"weo-wind-siting-annual-{args.year}.csv"
    annual_stats.to_csv(annual_path, index=False, float_format="%.8f")

    audit_path = outdir / f"weo-wind-siting-audit-{args.year}.csv"
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

    print()
    print("=" * 72)
    print("SITING-WEIGHTED WIND REDUCTION COMPLETE")
    print("=" * 72)
    print("Thresholds:", thresholds_path)
    print("Hourly:    ", hourly_path)
    print("Annual:    ", annual_path)
    print("Audit:     ", audit_path)
    print()
    print(
        annual_stats[
            ["weo_region", "siting_label", "mean_cf"]
        ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
    )
    print()
    print("RAW WIND FILES WERE NOT DELETED.")


if __name__ == "__main__":
    main()
