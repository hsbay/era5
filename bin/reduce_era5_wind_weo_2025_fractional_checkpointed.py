#!/usr/bin/env python3
"""
reduce_era5_wind_weo_2025_fractional.py

One-pass ERA5 100m wind reducer using fractional 0.25-degree cell overlap with
the seven WEO parent regions.

Validated wind physics retained:
    speed = hypot(u100, v100)
    turbine curve applied per ERA5 grid cell BEFORE geographical aggregation.

Lookup required:
    config/era5-grid-weo-region-025-fractional.csv.gz

Lookup columns:
    latitude, longitude, weo_region,
    overlap_fraction_of_cell, land_fraction_of_cell

Regional hourly weighting:
    weight = cos(latitude) * overlap_fraction_of_cell

Thus:
- coastal/border cells contribute fractionally;
- ocean-only cell area contributes nothing;
- no center-point forced assignment;
- no spatial coarsening of weather data.

Outputs:
    processed_wind_weo/monthly/weo-wind-hourly-YYYYMM.csv
    processed_wind_weo/monthly/weo-wind-cell-accum-YYYYMM.npz
      (written immediately after each month; used for restart/resume)
    processed_wind_weo/weo-wind-hourly-2025.csv
    processed_wind_weo/weo-wind-annual-2025.csv
    processed_wind_weo/weo-wind-cell-annual-2025.csv.gz
    processed_wind_weo/weo-wind-reduction-audit-2025.csv

No raw ERA5 files are deleted.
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

WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0
LAT_CHUNK = 80


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def wind_capacity_factor(speed):
    speed = np.asarray(speed, dtype=np.float32)
    cf = np.zeros_like(speed, dtype=np.float32)
    ramp = (speed >= WIND_CUT_IN) & (speed < WIND_RATED)
    rated = (speed >= WIND_RATED) & (speed < WIND_CUT_OUT)
    denom = WIND_RATED ** 3 - WIND_CUT_IN ** 3
    cf[ramp] = (speed[ramp] ** 3 - WIND_CUT_IN ** 3) / denom
    cf[rated] = 1.0
    return np.clip(cf, 0.0, 1.0)


def get_coord_var(nc, candidates):
    for name in candidates:
        if name in nc.variables:
            return np.asarray(nc.variables[name][:])
    raise RuntimeError(f"Missing coordinate {candidates}")


def get_data_var(nc, candidates):
    for name in candidates:
        if name in nc.variables:
            return nc.variables[name]
    possible = []
    skip = {"time", "latitude", "longitude", "lat", "lon", "utc_date", "quantization_info"}
    for name, var in nc.variables.items():
        if name not in skip and getattr(var, "ndim", 0) == 3:
            possible.append(name)
    require(len(possible) == 1, f"Could not identify data variable; 3-D={possible}")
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


def norm_lon_180(x):
    x = np.asarray(x, dtype=np.float64)
    return ((x + 180.0) % 360.0) - 180.0


def discover_pairs(raw_dir, year):
    pairs = []
    for month in range(1, 13):
        ym = f"{year}{month:02d}"
        u = sorted(raw_dir.glob(f"*100u*{ym}*.nc"))
        v = sorted(raw_dir.glob(f"*100v*{ym}*.nc"))
        require(len(u) == 1, f"{ym}: expected one 100u file, found {u}")
        require(len(v) == 1, f"{ym}: expected one 100v file, found {v}")
        pairs.append((ym, u[0], v[0]))
    return pairs


def load_fractional_lookup(path):
    require(path.exists(), f"Missing lookup: {path}")
    df = pd.read_csv(path)

    need = {
        "latitude", "longitude", "weo_region",
        "overlap_fraction_of_cell", "land_fraction_of_cell",
    }
    require(need <= set(df.columns), f"lookup missing {sorted(need-set(df.columns))}")

    bad = sorted(set(df["weo_region"]) - set(WEO_REGIONS))
    require(not bad, f"unknown WEO regions in lookup: {bad}")

    df = df.copy()
    df["latitude"] = df["latitude"].astype(float).round(6)
    df["longitude"] = norm_lon_180(df["longitude"].astype(float)).round(6)
    df["overlap_fraction_of_cell"] = df["overlap_fraction_of_cell"].astype(float)

    require(
        ((df["overlap_fraction_of_cell"] > 0) &
         (df["overlap_fraction_of_cell"] <= 1.000001)).all(),
        "lookup contains invalid overlap fractions",
    )

    return df


def build_weight_grids(lat, lon, lookup):
    lon180 = norm_lon_180(lon)
    lat_key = {float(round(v, 6)): i for i, v in enumerate(lat)}
    lon_key = {float(round(v, 6)): i for i, v in enumerate(lon180)}

    weights = np.zeros((len(WEO_REGIONS), len(lat), len(lon)), dtype=np.float32)

    missed = 0
    for row in lookup.itertuples(index=False):
        iy = lat_key.get(float(round(row.latitude, 6)))
        ix = lon_key.get(float(round(row.longitude, 6)))
        if iy is None or ix is None:
            missed += 1
            continue
        code = REGION_CODE[row.weo_region]
        weights[code, iy, ix] += float(row.overlap_fraction_of_cell)

    require(missed == 0, f"{missed} lookup rows did not match ERA5 grid")

    # Apply latitude area factor here once.
    coslat = np.cos(np.deg2rad(lat)).astype(np.float32)
    weights *= coslat[None, :, None]

    for code, region in enumerate(WEO_REGIONS):
        require(np.sum(weights[code]) > 0, f"zero total weight for {region}")

    return weights, lon180


def longest_true_run(mask):
    best = cur = 0
    for x in mask:
        if x:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument("--lookup", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()

    root = args.root
    lookup_path = args.lookup or (
        root / "config" / "era5-grid-weo-region-025-fractional.csv.gz"
    )
    outdir = args.outdir or (root / "processed_wind_weo")
    outdir.mkdir(parents=True, exist_ok=True)
    monthly_dir = outdir / "monthly"
    monthly_dir.mkdir(parents=True, exist_ok=True)

    lookup = load_fractional_lookup(lookup_path)
    pairs = discover_pairs(root / "raw", args.year)

    # Canonical grid.
    _, u0, v0 = pairs[0]
    with Dataset(u0) as uds, Dataset(v0) as vds:
        lat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
        lon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)
        require(np.array_equal(lat, get_coord_var(vds, ["latitude", "lat"])),
                "initial U/V latitude grids differ")
        require(np.array_equal(lon, get_coord_var(vds, ["longitude", "lon"])),
                "initial U/V longitude grids differ")

    print("Building fractional regional weights...")
    region_weights, lon180 = build_weight_grids(lat, lon, lookup)
    for code, region in enumerate(WEO_REGIONS):
        print(f"{region:28s} total weighted cell area={region_weights[code].sum():.3f}")

    hourly_times = []
    hourly_parts = {r: [] for r in WEO_REGIONS}

    # Annual cell summaries at original grid.
    cell_sum = np.zeros((len(lat), len(lon)), dtype=np.float64)
    cell_count = np.zeros((len(lat), len(lon)), dtype=np.uint16)
    cell_min = np.full((len(lat), len(lon)), np.inf, dtype=np.float32)
    cell_max = np.full((len(lat), len(lon)), -np.inf, dtype=np.float32)

    land_fraction = np.zeros((len(lat), len(lon)), dtype=np.float32)
    lat_key = {float(round(v, 6)): i for i, v in enumerate(lat)}
    lon_key = {float(round(v, 6)): i for i, v in enumerate(lon180)}
    for row in lookup.itertuples(index=False):
        iy = lat_key[float(round(row.latitude, 6))]
        ix = lon_key[float(round(row.longitude, 6))]
        land_fraction[iy, ix] = max(
            land_fraction[iy, ix],
            float(row.land_fraction_of_cell),
        )

    audits = []

    for ym, u_path, v_path in pairs:
        month_hourly_path = monthly_dir / f"weo-wind-hourly-{ym}.csv"
        month_cell_path = monthly_dir / f"weo-wind-cell-accum-{ym}.npz"

        # Resume support: a month counts as complete only when BOTH checkpoint
        # products exist and pass basic shape/column validation.
        if month_hourly_path.exists() and month_cell_path.exists():
            print()
            print("=" * 72)
            print("LOADING CHECKPOINT", ym)
            print("=" * 72)

            mh = pd.read_csv(month_hourly_path, parse_dates=["timestamp"])
            need_cols = ["timestamp"] + WEO_REGIONS
            require(
                all(c in mh.columns for c in need_cols),
                f"{ym}: monthly hourly checkpoint missing columns",
            )

            z = np.load(month_cell_path)
            require(z["cell_sum"].shape == cell_sum.shape, f"{ym}: cell_sum checkpoint shape mismatch")
            require(z["cell_count"].shape == cell_count.shape, f"{ym}: cell_count checkpoint shape mismatch")
            require(z["cell_min"].shape == cell_min.shape, f"{ym}: cell_min checkpoint shape mismatch")
            require(z["cell_max"].shape == cell_max.shape, f"{ym}: cell_max checkpoint shape mismatch")

            cell_sum += z["cell_sum"]
            cell_count += z["cell_count"]
            cell_min = np.minimum(cell_min, z["cell_min"])
            cell_max = np.maximum(cell_max, z["cell_max"])

            mtimes = pd.DatetimeIndex(mh["timestamp"])
            hourly_times.append(mtimes)
            for region in WEO_REGIONS:
                hourly_parts[region].append(mh[region].to_numpy(dtype=np.float64))

            audits.append({
                "year_month": ym,
                "hours": len(mh),
                "first_timestamp": str(mtimes[0]),
                "last_timestamp": str(mtimes[-1]),
                "u_file": str(u_path),
                "v_file": str(v_path),
                "source": "checkpoint",
            })
            print("checkpoint accepted; raw ERA5 month skipped")
            continue

        print()
        print("=" * 72)
        print("PROCESSING", ym)
        print("=" * 72)

        # Month-local cell accumulators are checkpointed immediately when the
        # month completes. Annual arrays are updated only from that checkpoint.
        month_cell_sum = np.zeros(cell_sum.shape, dtype=np.float64)
        month_cell_count = np.zeros(cell_count.shape, dtype=np.uint16)
        month_cell_min = np.full(cell_min.shape, np.inf, dtype=np.float32)
        month_cell_max = np.full(cell_max.shape, -np.inf, dtype=np.float32)

        with Dataset(u_path) as uds, Dataset(v_path) as vds:
            ulat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
            ulon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)
            vlat = get_coord_var(vds, ["latitude", "lat"]).astype(np.float64)
            vlon = get_coord_var(vds, ["longitude", "lon"]).astype(np.float64)

            require(np.array_equal(ulat, lat), f"{ym}: U latitude changed")
            require(np.array_equal(ulon, lon), f"{ym}: U longitude changed")
            require(np.array_equal(vlat, lat), f"{ym}: V latitude changed")
            require(np.array_equal(vlon, lon), f"{ym}: V longitude changed")

            tu = read_times(uds)
            tv = read_times(vds)
            require(tu.equals(tv), f"{ym}: U/V timestamps differ")

            uvar = get_data_var(uds, ["VAR_100U", "u100", "100u"])
            vvar = get_data_var(vds, ["VAR_100V", "v100", "100v"])
            require(uvar.shape == vvar.shape, f"{ym}: U/V shapes differ")

            nt = len(tu)
            month_num = {
                r: np.zeros(nt, dtype=np.float64) for r in WEO_REGIONS
            }
            month_den = {
                r: np.zeros(nt, dtype=np.float64) for r in WEO_REGIONS
            }

            for y0 in range(0, len(lat), LAT_CHUNK):
                y1 = min(y0 + LAT_CHUNK, len(lat))

                chunk_weights = region_weights[:, y0:y1, :]

                if not np.any(chunk_weights > 0):
                    print(
                        f" latitude rows {y0}:{y1} -- no mapped WEO land, skipped",
                        flush=True,
                    )
                    continue

                print(f" latitude rows {y0}:{y1}", flush=True)

                u = np.asarray(uvar[:, y0:y1, :], dtype=np.float32)
                v = np.asarray(vvar[:, y0:y1, :], dtype=np.float32)
                cf = wind_capacity_factor(np.hypot(u, v))
                del u, v

                valid = np.isfinite(cf)

                for code, region in enumerate(WEO_REGIONS):
                    w2 = chunk_weights[code]
                    if not np.any(w2 > 0):
                        continue

                    month_num[region] += np.sum(
                        np.where(valid, cf * w2[None, :, :], 0.0),
                        axis=(1, 2),
                        dtype=np.float64,
                    )
                    month_den[region] += np.sum(
                        np.where(valid, w2[None, :, :], 0.0),
                        axis=(1, 2),
                        dtype=np.float64,
                    )

                # Annual grid-cell summaries.
                csum = np.nansum(cf, axis=0, dtype=np.float64)
                ccnt = np.sum(valid, axis=0, dtype=np.uint16)
                cmin = np.nanmin(cf, axis=0)
                cmax = np.nanmax(cf, axis=0)

                month_cell_sum[y0:y1] += csum
                month_cell_count[y0:y1] += ccnt
                month_cell_min[y0:y1] = np.minimum(month_cell_min[y0:y1], cmin)
                month_cell_max[y0:y1] = np.maximum(month_cell_max[y0:y1], cmax)

                del cf

            month_hourly = pd.DataFrame({"timestamp": tu.tz_convert(None)})
            for region in WEO_REGIONS:
                require(np.all(month_den[region] > 0),
                        f"{ym}: zero denominator for {region}")
                vals = month_num[region] / month_den[region]
                require(np.all(np.isfinite(vals)), f"{ym}: non-finite CF for {region}")
                month_hourly[region] = vals

            # Write month checkpoints atomically enough for resume: temporary
            # filenames first, then replace final paths only after successful write.
            tmp_hourly = month_hourly_path.with_suffix(".csv.tmp")
            month_hourly.to_csv(tmp_hourly, index=False, float_format="%.8f")
            tmp_hourly.replace(month_hourly_path)

            tmp_cell = month_cell_path.with_suffix(".npz.tmp")
            with open(tmp_cell, "wb") as fh:
                np.savez_compressed(
                    fh,
                    cell_sum=month_cell_sum,
                    cell_count=month_cell_count,
                    cell_min=month_cell_min,
                    cell_max=month_cell_max,
                )
            tmp_cell.replace(month_cell_path)

            print("CHECKPOINT WROTE:", month_hourly_path)
            print("CHECKPOINT WROTE:", month_cell_path)

            # Update annual accumulators from the just-written month.
            cell_sum += month_cell_sum
            cell_count += month_cell_count
            cell_min = np.minimum(cell_min, month_cell_min)
            cell_max = np.maximum(cell_max, month_cell_max)

            hourly_times.append(pd.DatetimeIndex(month_hourly["timestamp"]))
            for region in WEO_REGIONS:
                hourly_parts[region].append(
                    month_hourly[region].to_numpy(dtype=np.float64)
                )

            audits.append({
                "year_month": ym,
                "hours": nt,
                "first_timestamp": str(tu[0]),
                "last_timestamp": str(tu[-1]),
                "u_file": str(u_path),
                "v_file": str(v_path),
                "source": "raw",
            })

    times = pd.DatetimeIndex(np.concatenate([x.values for x in hourly_times]))
    expected = pd.date_range(
        f"{args.year}-01-01 00:00:00",
        f"{args.year}-12-31 23:00:00",
        freq="h",
    )
    require(times.equals(expected),
            f"annual chronology mismatch: {len(times)} vs {len(expected)}")

    hourly = pd.DataFrame({"timestamp": times})
    for region in WEO_REGIONS:
        x = np.concatenate(hourly_parts[region])
        require(np.all(np.isfinite(x)), f"{region}: non-finite hourly CF")
        hourly[region] = x

    hourly_path = outdir / f"weo-wind-hourly-{args.year}.csv"
    hourly.to_csv(hourly_path, index=False, float_format="%.8f")

    annual_rows = []
    for region in WEO_REGIONS:
        x = hourly[region].to_numpy(dtype=np.float64)
        annual_rows.append({
            "weo_region": region,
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
            "longest_run_below_010_hours": int(longest_true_run(x < 0.10)),
        })

    annual = pd.DataFrame(annual_rows)
    annual_path = outdir / f"weo-wind-annual-{args.year}.csv"
    annual.to_csv(annual_path, index=False, float_format="%.8f")

    mean_cf = np.full(cell_sum.shape, np.nan, dtype=np.float32)
    ok = cell_count > 0
    mean_cf[ok] = (cell_sum[ok] / cell_count[ok]).astype(np.float32)

    # Store only land-overlap cells; enough for future siting/resource filters.
    yy, xx = np.where(land_fraction > 0)
    cells = pd.DataFrame({
        "latitude": lat[yy],
        "longitude": lon180[xx],
        "land_fraction_of_cell": land_fraction[yy, xx],
        "valid_hours": cell_count[yy, xx],
        "mean_cell_cf": mean_cf[yy, xx],
        "min_cell_cf": cell_min[yy, xx],
        "max_cell_cf": cell_max[yy, xx],
    })

    cells_path = outdir / f"weo-wind-cell-annual-{args.year}.csv.gz"
    cells.to_csv(cells_path, index=False, compression="gzip", float_format="%.8f")

    audit_path = outdir / f"weo-wind-reduction-audit-{args.year}.csv"
    pd.DataFrame(audits).to_csv(audit_path, index=False)

    print()
    print("=" * 72)
    print("WIND REDUCTION COMPLETE")
    print("=" * 72)
    print("Hourly:", hourly_path)
    print("Annual:", annual_path)
    print("Cell annual:", cells_path)
    print("Audit:", audit_path)
    print()
    print(annual.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print()
    print("RAW WIND FILES WERE NOT DELETED.")


if __name__ == "__main__":
    main()
