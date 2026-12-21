#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date

import pvlib


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

YEAR = 2025

LAT_CHUNK = 80

ALBEDO = 0.20

# Reference fixed-tilt PV system.
#
# This is deliberately a generic standardized PV system, because TPSS
# needs meteorological chronology / capacity factor rather than a model
# of the exact 2025 installed fleet.
PDC0 = 1.0
GAMMA_PDC = -0.004
TEMP_REF = 25.0

# PVWatts inverter defaults / reference values.
PDC0_INV = 1.0 / 0.96
ETA_INV_NOM = 0.96
ETA_INV_REF = 0.9637

REGIONS = {
    "NA_west":       (25, 55, -130, -100),
    "NA_central":    (25, 55, -100, -75),
    "NA_east":       (25, 55, -75, -55),
    "SA_north":      (-15, 15, -85, -35),
    "SA_south":      (-55, -15, -80, -35),
    "Europe_west":   (35, 65, -15, 15),
    "Europe_east":   (35, 65, 15, 45),
    "Africa_north":  (15, 38, -20, 40),
    "Africa_south":  (-35, 15, 10, 50),
    "India":         (5, 35, 65, 90),
    "EastAsia":      (20, 55, 90, 145),
    "SEAsia":        (-10, 20, 95, 140),
    "Australia":     (-45, -10, 110, 155),
    "MiddleEast":    (10, 40, 35, 65),
}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def norm_lon(lon):
    """Convert 0..360 longitudes to -180..180."""
    lon = np.asarray(lon, dtype=np.float64)
    return ((lon + 180.0) % 360.0) - 180.0


def wrap_azimuth_deg(x):
    return np.mod(x, 360.0)


def solar_position_vectorized(times_utc, lat_deg, lon_deg):
    """
    Vectorized solar position for arrays of:
        time: shape (T, 1, 1)
        lat:  shape (1, Y, 1)
        lon:  shape (1, 1, X)

    This uses the standard NOAA/NREL-style astronomical equations for
    solar declination, equation of time, zenith and azimuth.

    We use midpoint-of-hour timestamps for the hourly ERA5 radiation
    intervals.

    Returns:
        zenith_deg, azimuth_deg
        each shape (T, Y, X)
    """

    # Julian day from Unix timestamp.
    ts = np.array(
        [pd.Timestamp(t).timestamp() for t in times_utc],
        dtype=np.float64,
    )[:, None, None]

    jd = ts / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0

    geom_mean_long = np.mod(
        280.46646 + jc * (36000.76983 + jc * 0.0003032),
        360.0,
    )

    geom_mean_anom = (
        357.52911
        + jc * (35999.05029 - 0.0001537 * jc)
    )

    ecc = (
        0.016708634
        - jc * (0.000042037 + 0.0000001267 * jc)
    )

    mrad = np.deg2rad(geom_mean_anom)

    sun_eq = (
        np.sin(mrad)
        * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2 * mrad)
        * (0.019993 - 0.000101 * jc)
        + np.sin(3 * mrad)
        * 0.000289
    )

    sun_true_long = geom_mean_long + sun_eq

    omega = 125.04 - 1934.136 * jc
    sun_app_long = (
        sun_true_long
        - 0.00569
        - 0.00478 * np.sin(np.deg2rad(omega))
    )

    mean_obliq = (
        23.0
        + (
            26.0
            + (
                21.448
                - jc
                * (
                    46.815
                    + jc * (0.00059 - jc * 0.001813)
                )
            )
            / 60.0
        )
        / 60.0
    )

    obliq_corr = (
        mean_obliq
        + 0.00256 * np.cos(np.deg2rad(omega))
    )

    decl = np.arcsin(
        np.sin(np.deg2rad(obliq_corr))
        * np.sin(np.deg2rad(sun_app_long))
    )

    y = np.tan(np.deg2rad(obliq_corr) / 2.0) ** 2

    l0rad = np.deg2rad(geom_mean_long)

    eqtime = 4.0 * np.rad2deg(
        y * np.sin(2.0 * l0rad)
        - 2.0 * ecc * np.sin(mrad)
        + 4.0 * ecc * y * np.sin(mrad) * np.cos(2.0 * l0rad)
        - 0.5 * y * y * np.sin(4.0 * l0rad)
        - 1.25 * ecc * ecc * np.sin(2.0 * mrad)
    )

    # UTC minutes since midnight.
    utc_minutes = np.array(
        [
            pd.Timestamp(t).hour * 60.0
            + pd.Timestamp(t).minute
            + pd.Timestamp(t).second / 60.0
            for t in times_utc
        ],
        dtype=np.float64,
    )[:, None, None]

    lon = lon_deg[None, None, :]

    true_solar_minutes = np.mod(
        utc_minutes + eqtime + 4.0 * lon,
        1440.0,
    )

    hour_angle_deg = true_solar_minutes / 4.0 - 180.0
    hour_angle = np.deg2rad(hour_angle_deg)

    lat = np.deg2rad(lat_deg)[None, :, None]

    cos_zen = (
        np.sin(lat) * np.sin(decl)
        + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    )

    cos_zen = np.clip(cos_zen, -1.0, 1.0)
    zenith = np.arccos(cos_zen)

    # Solar azimuth: clockwise from north.
    az = np.arctan2(
        np.sin(hour_angle),
        np.cos(hour_angle) * np.sin(lat)
        - np.tan(decl) * np.cos(lat),
    )

    azimuth = wrap_azimuth_deg(np.rad2deg(az) + 180.0)

    return np.rad2deg(zenith), azimuth


def read_analysis_times(ds):
    tv = ds.variables["time"]
    vals = num2date(
        tv[:],
        units=tv.units,
        calendar=getattr(tv, "calendar", "standard"),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )

    return pd.DatetimeIndex(
        [pd.Timestamp(x, tz="UTC") for x in vals]
    )


def radiation_hour_map(paths, varname, target_month):
    """
    Build:
        start-of-hour timestamp -> (Path, forecast_initial_time index,
                                    forecast_hour index)

    forecast_hour=1 represents init .. init+1h, and is therefore labeled
    with the forecast initialization time in TPSS.
    """

    result = {}

    for path in paths:
        with Dataset(path) as ds:
            fit = ds.variables["forecast_initial_time"]
            fh = np.asarray(ds.variables["forecast_hour"][:], dtype=int)

            init_times = num2date(
                fit[:],
                units=fit.units,
                calendar=getattr(fit, "calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )

            for ii, init in enumerate(init_times):
                init = pd.Timestamp(init, tz="UTC")

                for jj, h in enumerate(fh):
                    # Start of interval.
                    timestamp = init + pd.Timedelta(hours=int(h) - 1)

                    if (
                        timestamp.year == YEAR
                        and timestamp.month == target_month
                    ):
                        if timestamp in result:
                            raise RuntimeError(
                                f"duplicate radiation hour {timestamp} "
                                f"for {varname}"
                            )

                        result[timestamp] = (path, ii, jj)

    return result


def open_cached(cache, path):
    ds = cache.get(path)
    if ds is None:
        ds = Dataset(path)
        cache[path] = ds
    return ds



# ----------------------------------------------------------------------
# WEO fractional geography / range processing
# ----------------------------------------------------------------------

WEO_REGIONS = [
    "North America",
    "Central and South America",
    "Europe",
    "Africa",
    "Middle East",
    "Eurasia",
    "Asia Pacific",
]


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load_fractional_lookup(path):
    require(path.exists(), f"missing WEO lookup: {path}")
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
    df["longitude"] = norm_lon(df["longitude"].astype(float)).round(6)
    df["overlap_fraction_of_cell"] = df["overlap_fraction_of_cell"].astype(float)
    df["land_fraction_of_cell"] = df["land_fraction_of_cell"].astype(float)
    return df


def build_geo_arrays(lat_all, lon_all, lookup, outdir):
    """Build fixed WEO weights and land-cell column mapping once."""
    lon180 = norm_lon(lon_all)
    lat_key = {float(round(v, 6)): i for i, v in enumerate(lat_all)}
    lon_key = {float(round(v, 6)): i for i, v in enumerate(lon180)}
    rcode = {r: i for i, r in enumerate(WEO_REGIONS)}

    weights = np.zeros((len(WEO_REGIONS), len(lat_all), len(lon_all)), dtype=np.float32)
    land_fraction = np.zeros((len(lat_all), len(lon_all)), dtype=np.float32)

    missed = 0
    for row in lookup.itertuples(index=False):
        iy = lat_key.get(float(round(row.latitude, 6)))
        ix = lon_key.get(float(round(row.longitude, 6)))
        if iy is None or ix is None:
            missed += 1
            continue
        weights[rcode[row.weo_region], iy, ix] += float(row.overlap_fraction_of_cell)
        land_fraction[iy, ix] = max(
            land_fraction[iy, ix], float(row.land_fraction_of_cell)
        )

    require(missed == 0, f"{missed} WEO lookup rows did not match ERA5 grid")

    # True regional area weighting on regular lat/lon grid.
    coslat = np.cos(np.deg2rad(lat_all)).astype(np.float32)
    weights *= coslat[None, :, None]

    for ri, region in enumerate(WEO_REGIONS):
        require(weights[ri].sum() > 0, f"zero WEO weight for {region}")

    yy, xx = np.where(land_fraction > 0)
    nland = len(yy)
    require(nland > 0, "no WEO land cells found")

    # Stable native-cell column order: grid order from north to south, west/east
    # in the ERA5 native longitude ordering.
    land_col_grid = np.full((len(lat_all), len(lon_all)), -1, dtype=np.int32)
    land_col_grid[yy, xx] = np.arange(nland, dtype=np.int32)

    index_path = outdir / "solar-land-cell-index.csv.gz"
    if not index_path.exists():
        idx = pd.DataFrame({
            "cell_id": np.arange(nland, dtype=np.int32),
            "grid_y": yy.astype(np.int16),
            "grid_x": xx.astype(np.int16),
            "latitude": lat_all[yy],
            "longitude": lon180[xx],
            "land_fraction_of_cell": land_fraction[yy, xx],
        })
        tmp = index_path.with_suffix(".csv.gz.tmp")
        idx.to_csv(tmp, index=False, compression="gzip", float_format="%.8f")
        tmp.replace(index_path)

    return weights, land_col_grid, nland, index_path


def find_one(directory, pattern, label):
    hits = sorted(directory.glob(pattern))
    require(len(hits) == 1, f"{directory.name} {label}: expected 1 file, found {hits}")
    return hits[0]


def validate_month_inputs(raw, month):
    ym = f"{YEAR}{month:02d}"
    d = raw / ym
    require(d.exists(), f"missing {d}")

    u10 = find_one(d, "*_165_10u.*.nc", "10U")
    v10 = find_one(d, "*_166_10v.*.nc", "10V")
    t2m = find_one(d, "*_167_2t.*.nc", "2T")

    ssrd_cur = sorted(d.glob("*_169_ssrd.*.nc"))
    fdir_cur = sorted(d.glob("*_021_fdir.*.nc"))
    require(len(ssrd_cur) == 2, f"{ym}: expected 2 SSRD files, found {len(ssrd_cur)}")
    require(len(fdir_cur) == 2, f"{ym}: expected 2 FDIR files, found {len(fdir_cur)}")

    prev = (
        pd.Timestamp(f"{YEAR}-{month:02d}-01", tz="UTC")
        - pd.offsets.MonthBegin(1)
    )
    prev_dir = raw / prev.strftime("%Y%m")
    require(prev_dir.exists(), f"missing previous radiation directory {prev_dir}")

    ssrd_prev = sorted(prev_dir.glob("*_169_ssrd.*.nc"))
    fdir_prev = sorted(prev_dir.glob("*_021_fdir.*.nc"))
    require(ssrd_prev, f"{ym}: no previous-month SSRD boundary file(s)")
    require(fdir_prev, f"{ym}: no previous-month FDIR boundary file(s)")

    return u10, v10, t2m, ssrd_prev + ssrd_cur, fdir_prev + fdir_cur


def process_month(month, raw, outdir, lookup):
    ym = f"{YEAR}{month:02d}"
    monthly = outdir / "monthly"
    monthly.mkdir(parents=True, exist_ok=True)

    hourly_path = monthly / f"weo-solar-hourly-{ym}.csv"
    cell_path = monthly / f"solar-land-cf-u16-{ym}.npy"
    audit_path = monthly / f"weo-solar-audit-{ym}.csv"

    # A month is considered complete only when both core checkpoint products exist.
    if hourly_path.exists() and cell_path.exists():
        try:
            chk = pd.read_csv(hourly_path, parse_dates=["timestamp"])
            expected_cols = ["timestamp"] + WEO_REGIONS
            if all(c in chk.columns for c in expected_cols):
                expected_n = len(pd.date_range(
                    f"{YEAR}-{month:02d}-01 00:00",
                    periods=len(chk), freq="h"
                ))
                arr = np.load(cell_path, mmap_mode="r")
                if arr.ndim == 2 and arr.shape[0] == len(chk) and expected_n == len(chk):
                    print(f"{ym}: checkpoint exists; skipping raw processing")
                    return
        except Exception:
            pass

    u10_path, v10_path, t2m_path, ssrd_paths, fdir_paths = validate_month_inputs(raw, month)

    print()
    print("=" * 72)
    print("PROCESSING", ym)
    print("=" * 72)
    print("SSRD files:")
    for p in ssrd_paths:
        print(" ", p)
    print("FDIR files:")
    for p in fdir_paths:
        print(" ", p)

    with Dataset(t2m_path) as ds:
        lat_all = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
        lon_all = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
        times = read_analysis_times(ds)

    expected = pd.date_range(
        f"{YEAR}-{month:02d}-01 00:00",
        periods=len(times), freq="h", tz="UTC"
    )
    require(times.equals(expected), f"{ym}: analysis chronology is not continuous")
    nhours = len(times)

    print(f"Analysis hours: {nhours}")
    print(f"First: {times[0]}")
    print(f"Last:  {times[-1]}")
    print(f"Grid:  {len(lat_all)} x {len(lon_all)}")

    for p, expected_var in [
        (u10_path, "VAR_10U"),
        (v10_path, "VAR_10V"),
        (t2m_path, "VAR_2T"),
    ]:
        with Dataset(p) as ds:
            require(read_analysis_times(ds).equals(times), f"time mismatch: {p}")
            require(expected_var in ds.variables, f"missing {expected_var}: {p}")

    ssrd_map = radiation_hour_map(ssrd_paths, "SSRD", month)
    fdir_map = radiation_hour_map(fdir_paths, "FDIR", month)
    missing_ssrd = [t for t in times if t not in ssrd_map]
    missing_fdir = [t for t in times if t not in fdir_map]
    require(not missing_ssrd, f"missing SSRD hours: first={missing_ssrd[:10]}")
    require(not missing_fdir, f"missing FDIR hours: first={missing_fdir[:10]}")
    print("Radiation chronology: complete")

    region_weights, land_col_grid, nland, index_path = build_geo_arrays(
        lat_all, lon_all, lookup, outdir
    )

    region_sum = np.zeros((len(WEO_REGIONS), nhours), dtype=np.float64)
    region_den = region_weights.reshape(len(WEO_REGIONS), -1).sum(axis=1).astype(np.float64)
    require(np.all(region_den > 0), "zero WEO regional denominator")

    # Native land-cell hourly CF checkpoint, quantized 0..1 -> uint16.
    # Max quantization error is about 1/65535 = 1.5e-5 CF.
    tmp_cell = Path(str(cell_path) + ".tmp")
    if tmp_cell.exists():
        tmp_cell.unlink()
    cell_mm = np.lib.format.open_memmap(
        tmp_cell, mode="w+", dtype=np.uint16, shape=(nhours, nland)
    )

    rad_cache = {}

    try:
        with (
            Dataset(u10_path) as ds_u,
            Dataset(v10_path) as ds_v,
            Dataset(t2m_path) as ds_t,
        ):
            uvar = ds_u.variables["VAR_10U"]
            vvar = ds_v.variables["VAR_10V"]
            tvar = ds_t.variables["VAR_2T"]

            lon = norm_lon(lon_all)

            for y0 in range(0, len(lat_all), LAT_CHUNK):
                y1 = min(y0 + LAT_CHUNK, len(lat_all))
                lat = lat_all[y0:y1]

                chunk_weights = region_weights[:, y0:y1, :]
                chunk_cols = land_col_grid[y0:y1, :]
                has_land = chunk_cols >= 0

                if not has_land.any():
                    print(
                        f"Latitude rows {y0:3d}:{y1:3d} -- no mapped WEO land, skipped",
                        flush=True,
                    )
                    continue

                print(
                    f"Latitude rows {y0:3d}:{y1:3d} "
                    f"({lat[0]:7.2f} to {lat[-1]:7.2f})",
                    flush=True,
                )

                land_cols = chunk_cols[has_land]

                for t0 in range(0, nhours, 24):
                    t1 = min(t0 + 24, nhours)
                    nt = t1 - t0
                    chunk_times = times[t0:t1]
                    midpoint = chunk_times + pd.Timedelta(minutes=30)

                    u10 = np.asarray(uvar[t0:t1, y0:y1, :], dtype=np.float32)
                    v10 = np.asarray(vvar[t0:t1, y0:y1, :], dtype=np.float32)
                    temp_air = np.asarray(tvar[t0:t1, y0:y1, :], dtype=np.float32) - 273.15
                    wind10 = np.hypot(u10, v10)
                    del u10, v10

                    ghi = np.empty((nt, y1-y0, len(lon_all)), dtype=np.float32)
                    dir_h = np.empty_like(ghi)

                    for kk, ts in enumerate(chunk_times):
                        spath, sii, sjj = ssrd_map[ts]
                        fpath, fii, fjj = fdir_map[ts]
                        sds = open_cached(rad_cache, spath)
                        fds = open_cached(rad_cache, fpath)
                        ghi[kk] = np.asarray(
                            sds.variables["SSRD"][sii, sjj, y0:y1, :],
                            dtype=np.float32,
                        ) / 3600.0
                        dir_h[kk] = np.asarray(
                            fds.variables["FDIR"][fii, fjj, y0:y1, :],
                            dtype=np.float32,
                        ) / 3600.0

                    np.maximum(ghi, 0.0, out=ghi)
                    np.maximum(dir_h, 0.0, out=dir_h)
                    dir_h = np.minimum(dir_h, ghi)

                    zenith, solar_azimuth = solar_position_vectorized(midpoint, lat, lon)
                    cosz = np.cos(np.deg2rad(zenith))

                    dni = np.zeros_like(ghi, dtype=np.float32)
                    good_sun = cosz > 0.065
                    np.divide(dir_h, cosz, out=dni, where=good_sun)
                    np.clip(dni, 0.0, 1400.0, out=dni)

                    dhi = ghi - dir_h
                    np.maximum(dhi, 0.0, out=dhi)

                    tilt = np.abs(lat)[None, :, None]
                    surface_azimuth = np.where(lat >= 0.0, 180.0, 0.0)[None, :, None]
                    dni_extra_1d = np.asarray(
                        pvlib.irradiance.get_extra_radiation(midpoint), dtype=np.float64
                    )
                    dni_extra = dni_extra_1d[:, None, None]

                    poa = pvlib.irradiance.get_total_irradiance(
                        surface_tilt=tilt,
                        surface_azimuth=surface_azimuth,
                        solar_zenith=zenith,
                        solar_azimuth=solar_azimuth,
                        dni=dni,
                        ghi=ghi,
                        dhi=dhi,
                        dni_extra=dni_extra,
                        albedo=ALBEDO,
                        model="haydavies",
                    )

                    poa_global = np.asarray(poa["poa_global"], dtype=np.float32)
                    np.nan_to_num(poa_global, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                    np.maximum(poa_global, 0.0, out=poa_global)

                    temp_cell = pvlib.temperature.noct_sam(
                        poa_global=poa_global,
                        temp_air=temp_air,
                        wind_speed=wind10,
                        noct=45.0,
                        module_efficiency=0.20,
                        transmittance_absorptance=0.9,
                        array_height=1,
                        mount_standoff=4,
                    )

                    pdc = pvlib.pvsystem.pvwatts_dc(
                        effective_irradiance=poa_global,
                        temp_cell=temp_cell,
                        pdc0=PDC0,
                        gamma_pdc=GAMMA_PDC,
                        temp_ref=TEMP_REF,
                    )

                    pac = pvlib.inverter.pvwatts(
                        pdc=pdc,
                        pdc0=PDC0_INV,
                        eta_inv_nom=ETA_INV_NOM,
                        eta_inv_ref=ETA_INV_REF,
                    )

                    cf = np.asarray(pac, dtype=np.float32)
                    np.nan_to_num(cf, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                    np.clip(cf, 0.0, 1.0, out=cf)

                    # Fractional WEO land aggregation after cell-level PV physics.
                    for ri in range(len(WEO_REGIONS)):
                        w2 = chunk_weights[ri]
                        if not np.any(w2 > 0):
                            continue
                        region_sum[ri, t0:t1] += np.sum(
                            cf * w2[None, :, :], axis=(1, 2), dtype=np.float64
                        )

                    # Preserve native 0.25-degree land-cell hourly CF.
                    # Boolean selection returns cells in stable row-major grid order.
                    land_cf = cf[:, has_land]
                    q = np.rint(land_cf * 65535.0).astype(np.uint16)
                    cell_mm[t0:t1, land_cols] = q

                    del (
                        wind10, temp_air, ghi, dir_h, zenith, solar_azimuth,
                        cosz, dni, dhi, poa, poa_global, temp_cell, pdc, pac,
                        cf, land_cf, q,
                    )

    finally:
        for ds in rad_cache.values():
            ds.close()
        cell_mm.flush()
        del cell_mm

    result = pd.DataFrame({"timestamp": times.tz_convert(None)})
    summary_rows = []

    for ri, region in enumerate(WEO_REGIONS):
        vals = region_sum[ri] / region_den[ri]
        require(np.all(np.isfinite(vals)), f"nonfinite output: {region}")
        require(vals.min() >= -1e-9 and vals.max() <= 1.000001,
                f"CF out of bounds for {region}: {vals.min()}, {vals.max()}")
        result[region] = vals
        summary_rows.append({
            "year_month": ym,
            "weo_region": region,
            "mean_cf": float(vals.mean()),
            "min_cf": float(vals.min()),
            "max_cf": float(vals.max()),
        })

    tmp_hourly = hourly_path.with_suffix(".csv.tmp")
    result.to_csv(tmp_hourly, index=False, float_format="%.8f")
    tmp_hourly.replace(hourly_path)

    tmp_cell.replace(cell_path)

    audit = pd.DataFrame([{
        "year_month": ym,
        "hours": nhours,
        "first_timestamp": str(times[0]),
        "last_timestamp": str(times[-1]),
        "grid_lat": len(lat_all),
        "grid_lon": len(lon_all),
        "land_cells": nland,
        "quantization": "uint16 CF = round(cf*65535)",
        "land_cell_index": str(index_path),
        "hourly_output": str(hourly_path),
        "cell_output": str(cell_path),
    }])
    audit.to_csv(audit_path, index=False)

    summary_path = monthly / f"weo-solar-summary-{ym}.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, float_format="%.8f")

    print()
    print("CHECKPOINT WROTE:", hourly_path)
    print("CHECKPOINT WROTE:", cell_path)
    print("AUDIT WROTE:     ", audit_path)
    print("SUMMARY WROTE:   ", summary_path)
    print()
    for row in summary_rows:
        print(
            f"{row['weo_region']:28s} "
            f"mean={row['mean_cf']:.5f} "
            f"min={row['min_cf']:.5f} "
            f"max={row['max_cf']:.5f}"
        )


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(
            f"usage: {Path(sys.argv[0]).name} START_MONTH [END_MONTH]\n"
            "examples:\n"
            "  reduce_era5_solar_weo_range.py 1 3\n"
            "  reduce_era5_solar_weo_range.py 4 6\n"
            "  reduce_era5_solar_weo_range.py 7\n"
        )

    start = int(sys.argv[1])
    end = int(sys.argv[2]) if len(sys.argv) == 3 else start
    require(1 <= start <= 12 and 1 <= end <= 12 and start <= end,
            "months must satisfy 1 <= START <= END <= 12")

    root = Path(__file__).resolve().parents[1]
    raw = root / "raw_solar"
    outdir = root / "processed_solar_weo"
    outdir.mkdir(parents=True, exist_ok=True)

    lookup = load_fractional_lookup(
        root / "config" / "era5-grid-weo-region-025-fractional.csv.gz"
    )

    print(f"Processing solar months {start:02d}..{end:02d}")
    print("Raw root:", raw)
    print("Output:  ", outdir)

    # Verify the complete requested range before starting expensive work.
    for month in range(start, end + 1):
        validate_month_inputs(raw, month)
    print("Input file structure: complete for requested range")

    for month in range(start, end + 1):
        process_month(month, raw, outdir, lookup)

    print()
    print("=" * 72)
    print(f"SOLAR RANGE COMPLETE: {start:02d}..{end:02d}")
    print("=" * 72)
    print("Raw solar files were NOT deleted or moved.")


if __name__ == "__main__":
    main()
