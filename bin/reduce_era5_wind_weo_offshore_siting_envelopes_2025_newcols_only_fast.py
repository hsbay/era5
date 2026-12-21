#!/usr/bin/env python3
"""
reduce_era5_wind_weo_offshore_siting_envelopes_2025_newcols_only_fast.py

Checkpointed two-pass ERA5 offshore-wind reducer for the seven WEO parent
regions.  It mirrors the validated TPSS land-wind physics while replacing the
land-overlap lookup with a GEBCO-derived offshore technical-eligibility lookup.

Pass 1
------
Read raw monthly ERA5 100m U/V once to compute annual native-cell:
    * mean 100m wind speed
    * mean capacity factor
for spatially eligible offshore cells.

Default resource threshold:
    annual mean 100m wind speed >= 7 m/s

Pass 2
------
Within each WEO region, rank surviving offshore cells by annual mean cell CF and
construct resource envelopes by fraction of eligible area:
    top61-top69 and top71-top75 only

Boundary cells are fractionally included to hit the requested weighted-area
fraction.  Raw 100m U/V is reread and the turbine curve is applied per ERA5 cell
BEFORE regional aggregation, exactly as in the final land-wind reducer.

Default output profiles are combined offshore.  With
--include-foundation-profiles, separate fixed-bottom and floating envelopes are
also generated.  The latter costs more RAM; combined-only intentionally matches
the ~91-profile memory footprint of the land reducer.

Validated wind physics retained
-------------------------------
    speed = hypot(u100, v100)
    cut-in = 3 m/s
    rated  = 12 m/s
    cut-out = 25 m/s
    cubic ramp between cut-in and rated

Spatial weighting
-----------------
The GEBCO lookup supplies fractional depth-eligible area.  Envelope area weight:
    cos(latitude) * eligible depth fraction * envelope boundary fraction

For foundation-specific profiles, eligible depth fraction is replaced by the
fixed-bottom or floating fraction.

This script is a technical-resource chronology generator, not a project-siting
or lease-area model.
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
SITING_PCTS = [61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75]
WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0
LAT_CHUNK = 80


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
    skip = {"time", "latitude", "longitude", "lat", "lon", "utc_date", "quantization_info"}
    for name, var in nc.variables.items():
        if name not in skip and getattr(var, "ndim", 0) == 3:
            possible.append(name)
    require(len(possible) == 1, f"Could not uniquely identify 3-D data variable; candidates={possible}")
    return nc.variables[possible[0]]


def read_times(nc):
    t = nc.variables["time"]
    dates = num2date(
        t[:], units=t.units, calendar=getattr(t, "calendar", "standard"),
        only_use_cftime_datetimes=False, only_use_python_datetimes=True,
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
    df = pd.read_csv(path)
    need = {
        "latitude", "longitude", "weo_region",
        "depth_eligible_fraction_of_cell",
        "fixed_bottom_fraction_of_cell",
        "floating_fraction_of_cell",
        "eligible_area_weight",
        "fixed_bottom_area_weight",
        "floating_area_weight",
    }
    require(need <= set(df.columns), f"Offshore lookup missing {sorted(need - set(df.columns))}")
    df = df.copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce").round(6)
    df["longitude"] = norm_lon_180(pd.to_numeric(df["longitude"], errors="coerce")).round(6)
    for c in [
        "depth_eligible_fraction_of_cell", "fixed_bottom_fraction_of_cell",
        "floating_fraction_of_cell", "eligible_area_weight",
        "fixed_bottom_area_weight", "floating_area_weight",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    require(df[list(need - {"weo_region"})].notna().all().all(), "Non-numeric/null offshore lookup values")
    require(set(df["weo_region"]) <= set(WEO_REGIONS), "Unknown WEO region in offshore lookup")
    require((df["eligible_area_weight"] > 0).all(), "Offshore lookup has non-positive eligible weights")
    require(not df.duplicated(["latitude", "longitude"]).any(), "Offshore lookup has duplicate ERA5 coordinates")
    return df


def canonical_grid(pairs):
    _, up, vp = pairs[0]
    with Dataset(up) as uds, Dataset(vp) as vds:
        lat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
        lon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)
        require(np.array_equal(lat, get_coord_var(vds, ["latitude", "lat"]).astype(np.float64)),
                "Initial U/V latitude grids differ")
        require(np.array_equal(lon, get_coord_var(vds, ["longitude", "lon"]).astype(np.float64)),
                "Initial U/V longitude grids differ")
    return lat, lon


def lookup_grid_indices(lat, lon, lookup):
    lon180 = norm_lon_180(lon)
    lat_key = {float(round(v, 6)): i for i, v in enumerate(lat)}
    lon_key = {float(round(v, 6)): i for i, v in enumerate(lon180)}
    iy = np.array([lat_key.get(float(x)) for x in lookup["latitude"]], dtype=object)
    ix = np.array([lon_key.get(float(x)) for x in lookup["longitude"]], dtype=object)
    bad = pd.isna(iy) | pd.isna(ix)
    require(not np.any(bad), f"{int(np.sum(bad))} offshore lookup rows do not match ERA5 grid")
    return iy.astype(np.int32), ix.astype(np.int32)


def validate_cell_checkpoint(path: Path, expected_ym: str, shape):
    if not path.exists():
        return None
    try:
        z = np.load(path)
        for k in ["speed_sum", "cf_sum", "count"]:
            if k not in z or z[k].shape != shape:
                return None
        if str(z.get("year_month", "")) not in ("", expected_ym):
            return None
        return z
    except Exception:
        return None


def first_pass_cell_resource(pairs, lat, lon, lookup, outdir: Path, lat_chunk: int):
    """Annual mean speed/CF on lookup cells, with monthly checkpoints."""
    iy_lookup, ix_lookup = lookup_grid_indices(lat, lon, lookup)
    lookup_mask = np.zeros((len(lat), len(lon)), dtype=bool)
    lookup_mask[iy_lookup, ix_lookup] = True

    annual_speed_sum = np.zeros((len(lat), len(lon)), dtype=np.float64)
    annual_cf_sum = np.zeros((len(lat), len(lon)), dtype=np.float64)
    annual_count = np.zeros((len(lat), len(lon)), dtype=np.uint16)
    checkpoint_dir = outdir / "cell_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for ym, u_path, v_path in pairs:
        cp = checkpoint_dir / f"offshore-cell-resource-{ym}.npz"
        cached = validate_cell_checkpoint(cp, ym, annual_speed_sum.shape)
        if cached is not None:
            print(f"PASS 1 {ym}: loading checkpoint {cp}")
            annual_speed_sum += cached["speed_sum"]
            annual_cf_sum += cached["cf_sum"]
            annual_count += cached["count"]
            cached.close()
            continue

        print(f"PASS 1 {ym}: processing raw ERA5")
        month_speed = np.zeros_like(annual_speed_sum)
        month_cf = np.zeros_like(annual_cf_sum)
        month_count = np.zeros_like(annual_count)

        with Dataset(u_path) as uds, Dataset(v_path) as vds:
            ulat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
            ulon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)
            vlat = get_coord_var(vds, ["latitude", "lat"]).astype(np.float64)
            vlon = get_coord_var(vds, ["longitude", "lon"]).astype(np.float64)
            require(np.array_equal(ulat, lat) and np.array_equal(vlat, lat), f"{ym}: latitude grid changed")
            require(np.array_equal(ulon, lon) and np.array_equal(vlon, lon), f"{ym}: longitude grid changed")
            tu = read_times(uds); tv = read_times(vds)
            require(tu.equals(tv), f"{ym}: U/V timestamps differ")
            uvar = get_data_var(uds, ["VAR_100U", "u100", "100u"])
            vvar = get_data_var(vds, ["VAR_100V", "v100", "100v"])
            require(uvar.shape == vvar.shape, f"{ym}: U/V data shapes differ")

            for y0 in range(0, len(lat), lat_chunk):
                y1 = min(y0 + lat_chunk, len(lat))
                mask = lookup_mask[y0:y1]
                if not np.any(mask):
                    continue
                print(f"  latitude rows {y0}:{y1}", flush=True)
                u = np.asarray(uvar[:, y0:y1, :], dtype=np.float32)
                v = np.asarray(vvar[:, y0:y1, :], dtype=np.float32)
                speed = np.hypot(u, v).astype(np.float32, copy=False)
                del u, v
                cf = wind_capacity_factor(speed)
                valid = np.isfinite(speed) & np.isfinite(cf)
                # Only persist lookup cells; all other grid cells remain zero.
                m3 = mask[None, :, :]
                month_speed[y0:y1] += np.where(valid & m3, speed, 0.0).sum(axis=0, dtype=np.float64)
                month_cf[y0:y1] += np.where(valid & m3, cf, 0.0).sum(axis=0, dtype=np.float64)
                month_count[y0:y1] += np.sum(valid & m3, axis=0, dtype=np.uint16)
                del speed, cf, valid

        tmp = cp.with_suffix(".npz.tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, speed_sum=month_speed, cf_sum=month_cf,
                                count=month_count, year_month=np.array(ym))
        tmp.replace(cp)
        annual_speed_sum += month_speed
        annual_cf_sum += month_cf
        annual_count += month_count
        print(f"  checkpoint wrote {cp}")

    count = annual_count[iy_lookup, ix_lookup].astype(np.float64)
    require(np.all(count > 0), "One or more offshore lookup cells have no valid ERA5 hours")
    out = lookup.copy()
    out["valid_hours"] = count.astype(int)
    out["mean_wind_speed_100m_mps"] = annual_speed_sum[iy_lookup, ix_lookup] / count
    out["mean_cell_cf"] = annual_cf_sum[iy_lookup, ix_lookup] / count
    return out


def make_siting_table(cells, min_mean_wind_speed, include_foundation_profiles):
    cells = cells[cells["mean_wind_speed_100m_mps"] >= min_mean_wind_speed].copy()
    require(len(cells) > 0, "No offshore cells survive annual-mean wind-speed threshold")

    classes = [("offshore", "eligible_area_weight")]
    if include_foundation_profiles:
        classes += [
            ("fixed", "fixed_bottom_area_weight"),
            ("floating", "floating_area_weight"),
        ]

    threshold_rows = []
    selected_parts = []

    for profile_class, weight_col in classes:
        for region in WEO_REGIONS:
            r = cells[(cells["weo_region"] == region) & (cells[weight_col] > 0)].copy()
            if len(r) == 0:
                # Foundation-specific class can genuinely be absent in a region.
                if profile_class == "offshore":
                    raise RuntimeError(f"No offshore resource cells for {region}")
                continue

            r = r.sort_values(["mean_cell_cf", "latitude", "longitude"],
                              ascending=[False, False, True]).reset_index(drop=True)
            w = r[weight_col].to_numpy(dtype=np.float64)
            total = float(w.sum())
            require(total > 0, f"Zero weighted offshore area for {region} {profile_class}")
            cumulative_before = np.concatenate(([0.0], np.cumsum(w[:-1])))

            for pct in SITING_PCTS:
                target = total * pct / 100.0
                remaining = target - cumulative_before
                select_fraction = np.clip(
                    np.divide(remaining, w, out=np.zeros_like(remaining), where=w > 0),
                    0.0, 1.0,
                )
                selected_weight = w * select_fraction
                selected_area = float(selected_weight.sum())
                require(np.isclose(selected_area, target, rtol=0, atol=max(1e-7, total * 1e-10)),
                        f"{region} {profile_class} top{pct:02d}: selected-area mismatch")
                positive = select_fraction > 0
                resource_mean = float(np.sum(selected_weight * r["mean_cell_cf"].to_numpy()) / selected_area)
                threshold_cf = float(r.loc[positive, "mean_cell_cf"].min())
                threshold_speed = float(r.loc[positive, "mean_wind_speed_100m_mps"].min())

                threshold_rows.append({
                    "weo_region": region,
                    "profile_class": profile_class,
                    "siting_pct": pct,
                    "siting_label": f"top{pct:02d}",
                    "regional_weighted_eligible_fraction": pct / 100.0,
                    "selected_weighted_area": selected_area,
                    "total_weighted_area": total,
                    "resource_mean_cell_cf": resource_mean,
                    "minimum_included_cell_cf": threshold_cf,
                    "minimum_included_mean_wind_speed_100m_mps": threshold_speed,
                    "selected_lookup_rows": int(np.sum(positive)),
                    "global_min_mean_wind_speed_100m_mps": min_mean_wind_speed,
                })

                part = r.loc[positive, ["latitude", "longitude", "weo_region", "mean_cell_cf",
                                        "mean_wind_speed_100m_mps"]].copy()
                part["profile_class"] = profile_class
                part["siting_pct"] = pct
                part["selection_fraction"] = select_fraction[positive]
                part["effective_weight"] = selected_weight[positive]
                selected_parts.append(part)

    return pd.DataFrame(threshold_rows), pd.concat(selected_parts, ignore_index=True)


def build_weight_cube(lat, lon, selected):
    lon180 = norm_lon_180(lon)
    lat_key = {float(round(v, 6)): i for i, v in enumerate(lat)}
    lon_key = {float(round(v, 6)): i for i, v in enumerate(lon180)}

    unique_profiles = (
        selected[["weo_region", "profile_class", "siting_pct"]]
        .drop_duplicates()
        .sort_values(["profile_class", "weo_region", "siting_pct"])
    )
    profile_meta = []
    profile_index = {}
    for row in unique_profiles.itertuples(index=False):
        if row.profile_class == "offshore":
            label = f"{row.weo_region}__top{int(row.siting_pct):02d}"
        else:
            label = f"{row.weo_region}__{row.profile_class}_top{int(row.siting_pct):02d}"
        key = (row.weo_region, row.profile_class, int(row.siting_pct))
        profile_index[key] = len(profile_meta)
        profile_meta.append((row.weo_region, row.profile_class, int(row.siting_pct), label))

    weights = np.zeros((len(profile_meta), len(lat), len(lon)), dtype=np.float32)
    missed = 0
    for row in selected.itertuples(index=False):
        iy = lat_key.get(float(round(row.latitude, 6)))
        ix = lon_key.get(float(round(row.longitude, 6)))
        if iy is None or ix is None:
            missed += 1
            continue
        key = (row.weo_region, row.profile_class, int(row.siting_pct))
        weights[profile_index[key], iy, ix] += float(row.effective_weight)
    require(missed == 0, f"{missed} selected offshore rows did not match ERA5 grid")
    for pi, meta in enumerate(profile_meta):
        require(weights[pi].sum() > 0, f"Zero profile weight for {meta}")
    return weights, profile_meta


def validate_hourly_checkpoint(path, expected_ym, labels):
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, parse_dates=["timestamp"])
    except Exception:
        return None
    need = ["timestamp"] + labels
    if not all(c in df.columns for c in need) or len(df) == 0:
        return None
    ts = pd.DatetimeIndex(df["timestamp"])
    if not ts.is_monotonic_increasing or ts.has_duplicates:
        return None
    if not all(ts.strftime("%Y%m") == expected_ym):
        return None
    for c in labels:
        if pd.to_numeric(df[c], errors="coerce").isna().any():
            return None
    # Existing checkpoints may contain the broader legacy envelope set.
    # Keep only what this new-columns-only pass needs.
    return df[["timestamp"] + labels].copy()


def longest_true_run(mask):
    best = cur = 0
    for x in mask:
        if x:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def second_pass_hourly(pairs, lat, lon, weights, profile_meta, outdir: Path, lat_chunk: int):
    monthly_dir = outdir / "monthly"
    monthly_dir.mkdir(parents=True, exist_ok=True)
    labels = [x[3] for x in profile_meta]
    annual_months = []
    audit_rows = []

    for ym, u_path, v_path in pairs:
        month_path = monthly_dir / f"weo-wind-offshore-siting-hourly-{ym}.csv"
        cached = validate_hourly_checkpoint(month_path, ym, labels)
        if cached is not None:
            print(f"PASS 2 {ym}: loading checkpoint {month_path}")
            annual_months.append(cached)
            audit_rows.append({"year_month": ym, "hours": len(cached), "source": "checkpoint",
                               "u_file": str(u_path), "v_file": str(v_path)})
            continue

        print(f"PASS 2 {ym}: processing raw ERA5")
        with Dataset(u_path) as uds, Dataset(v_path) as vds:
            ulat = get_coord_var(uds, ["latitude", "lat"]).astype(np.float64)
            ulon = get_coord_var(uds, ["longitude", "lon"]).astype(np.float64)
            vlat = get_coord_var(vds, ["latitude", "lat"]).astype(np.float64)
            vlon = get_coord_var(vds, ["longitude", "lon"]).astype(np.float64)
            require(np.array_equal(ulat, lat) and np.array_equal(vlat, lat), f"{ym}: latitude grid changed")
            require(np.array_equal(ulon, lon) and np.array_equal(vlon, lon), f"{ym}: longitude grid changed")
            tu = read_times(uds); tv = read_times(vds)
            require(tu.equals(tv), f"{ym}: U/V timestamps differ")
            uvar = get_data_var(uds, ["VAR_100U", "u100", "100u"])
            vvar = get_data_var(vds, ["VAR_100V", "v100", "100v"])
            nt = len(tu)
            numer = np.zeros((len(labels), nt), dtype=np.float64)
            denom = np.zeros((len(labels), nt), dtype=np.float64)

            for y0 in range(0, len(lat), lat_chunk):
                y1 = min(y0 + lat_chunk, len(lat))
                chunk_weights = weights[:, y0:y1, :]
                if not np.any(chunk_weights > 0):
                    continue
                print(f"  latitude rows {y0}:{y1}", flush=True)
                u = np.asarray(uvar[:, y0:y1, :], dtype=np.float32)
                v = np.asarray(vvar[:, y0:y1, :], dtype=np.float32)
                cf = wind_capacity_factor(np.hypot(u, v))
                del u, v
                valid = np.isfinite(cf)

                # Reduce all offshore region/envelope profiles at once.
                nt_chunk = cf.shape[0]
                cf2 = np.where(valid, cf, 0.0).reshape(nt_chunk, -1)
                valid2 = valid.reshape(nt_chunk, -1).astype(np.float32, copy=False)
                wflat = chunk_weights.reshape(len(labels), -1).astype(np.float32, copy=False)

                numer += (cf2 @ wflat.T).T.astype(np.float64, copy=False)
                denom += (valid2 @ wflat.T).T.astype(np.float64, copy=False)

                del cf, cf2, valid2, wflat

        require(np.all(denom > 0), f"{ym}: one or more offshore profile-hour denominators are zero")
        month_cols = {"timestamp": tu.tz_convert(None)}
        for pi, label in enumerate(labels):
            vals = numer[pi] / denom[pi]
            require(np.all(np.isfinite(vals)), f"{ym}: non-finite values in {label}")
            month_cols[label] = vals
        month = pd.DataFrame(month_cols)
        tmp = month_path.with_suffix(".csv.tmp")
        month.to_csv(tmp, index=False, float_format="%.8f")
        tmp.replace(month_path)
        annual_months.append(month)
        audit_rows.append({"year_month": ym, "hours": nt, "source": "raw",
                           "u_file": str(u_path), "v_file": str(v_path)})
        print(f"  checkpoint wrote {month_path}")

    annual_hourly = pd.concat(annual_months, ignore_index=True)
    annual_hourly["timestamp"] = pd.to_datetime(annual_hourly["timestamp"], errors="raise")
    return annual_hourly, pd.DataFrame(audit_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--lookup", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--cell-annual", type=Path, default=None,
                    help="Reuse an existing offshore native-cell annual resource CSV(.gz) and skip Pass 1")
    ap.add_argument("--min-mean-wind-speed", type=float, default=7.0,
                    help="Annual mean 100m wind-speed resource floor in m/s; default 7")
    ap.add_argument("--lat-chunk", type=int, default=LAT_CHUNK,
                    help="ERA5 latitude rows per raw read; default 80, lower if thermally/memory constrained")
    ap.add_argument("--include-foundation-profiles", action="store_true",
                    help="Also build fixed-bottom and floating envelope profiles; uses more RAM")
    args = ap.parse_args()

    root = args.root.resolve()
    if args.raw_dir is not None:
        raw_dir = args.raw_dir.resolve()
    elif (root / "raw" / "wind").exists():
        raw_dir = (root / "raw" / "wind").resolve()
    else:
        raw_dir = (root / "raw").resolve()
    lookup_path = (args.lookup or (root / "config/era5-grid-weo-region-025-offshore-eligible.csv.gz")).resolve()
    outdir = (args.outdir or (root / "processed_fine_wind_weo_offshore")).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    require(lookup_path.exists(), f"Missing offshore lookup: {lookup_path}")
    require(args.lat_chunk > 0, "lat-chunk must be positive")

    lookup = load_lookup(lookup_path)
    pairs = discover_pairs(raw_dir, args.year)
    lat, lon = canonical_grid(pairs)

    # Reuse the expensive native-cell annual resource pass whenever possible.
    candidate_cell_paths = []
    if args.cell_annual is not None:
        candidate_cell_paths.append(args.cell_annual.resolve())
    candidate_cell_paths += [
        outdir / f"weo-wind-offshore-cell-annual-{args.year}.csv.gz",
        root / "processed_wind_weo_offshore_siting" / f"weo-wind-offshore-cell-annual-{args.year}.csv.gz",
    ]
    cell_path = next((p for p in candidate_cell_paths if p.exists()), None)

    if cell_path is not None:
        print("Reusing offshore annual native-cell resource:", cell_path)
        cells = pd.read_csv(cell_path)
        need_cells = {"latitude", "longitude", "weo_region", "mean_wind_speed_100m_mps", "mean_cell_cf"}
        require(need_cells <= set(cells.columns),
                f"Existing cell annual file missing {sorted(need_cells - set(cells.columns))}")
    else:
        print("=" * 78)
        print("OFFSHORE WIND PASS 1: ANNUAL NATIVE-CELL RESOURCE")
        print("=" * 78)
        cells = first_pass_cell_resource(pairs, lat, lon, lookup, outdir, args.lat_chunk)
        cell_path = outdir / f"weo-wind-offshore-cell-annual-{args.year}.csv.gz"
        cells.to_csv(cell_path, index=False, compression="gzip", float_format="%.8f")
        print("Cell annual:", cell_path)

    print()
    print("Deriving offshore resource-ranked siting envelopes...")
    thresholds, selected = make_siting_table(
        cells, args.min_mean_wind_speed, args.include_foundation_profiles
    )
    threshold_path = outdir / f"offshore-wind-siting-thresholds-{args.year}.csv"
    thresholds.to_csv(threshold_path, index=False, float_format="%.10f")
    selected_path = outdir / f"offshore-wind-selected-envelope-cells-{args.year}.csv.gz"
    selected.to_csv(selected_path, index=False, compression="gzip", float_format="%.8f")

    print()
    print("Building fixed profile-weight arrays...")
    weights, profile_meta = build_weight_cube(lat, lon, selected)
    print(f"Profiles: {len(profile_meta)}")
    print(f"Weight cube RAM: {weights.nbytes / (1024**3):.2f} GiB")

    print()
    print("=" * 78)
    print("OFFSHORE WIND PASS 2: HOURLY SITING PROFILES")
    print("=" * 78)
    annual_hourly, audit = second_pass_hourly(
        pairs, lat, lon, weights, profile_meta, outdir, args.lat_chunk
    )

    expected = pd.date_range(
        f"{args.year}-01-01 00:00:00", f"{args.year}-12-31 23:00:00", freq="h"
    )
    actual = pd.DatetimeIndex(annual_hourly["timestamp"])
    require(actual.equals(expected),
            f"Annual chronology mismatch: got {len(actual)} timestamps; expected {len(expected)}")

    hourly_path = outdir / f"weo-wind-offshore-siting-hourly-{args.year}.csv"
    annual_hourly.to_csv(hourly_path, index=False, float_format="%.8f")

    stats = []
    for region, profile_class, pct, label in profile_meta:
        x = annual_hourly[label].to_numpy(dtype=np.float64)
        stats.append({
            "weo_region": region,
            "profile_class": profile_class,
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
            "longest_run_below_010_hours": int(longest_true_run(x < 0.10)),
        })
    annual = pd.DataFrame(stats)
    annual_path = outdir / f"weo-wind-offshore-siting-annual-{args.year}.csv"
    annual.to_csv(annual_path, index=False, float_format="%.8f")
    audit_path = outdir / f"weo-wind-offshore-siting-audit-{args.year}.csv"
    audit.to_csv(audit_path, index=False)

    print()
    print("=" * 78)
    print("OFFSHORE SITING-WEIGHTED WIND REDUCTION COMPLETE")
    print("=" * 78)
    print("Lookup:      ", lookup_path)
    print("Cell annual: ", cell_path)
    print("Thresholds:  ", threshold_path)
    print("Selected:    ", selected_path)
    print("Hourly:      ", hourly_path)
    print("Annual:      ", annual_path)
    print("Audit:       ", audit_path)
    print()
    print(annual[["weo_region", "profile_class", "siting_label", "mean_cf"]].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))


if __name__ == "__main__":
    main()
