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


def radiation_hour_map(paths, varname):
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
                        and timestamp.month == TARGET_MONTH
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


def region_masks(lat, lon):
    """
    Region masks and area weights for this latitude chunk.
    Longitudes are normalized to -180..180.
    """

    lon2 = norm_lon(lon)

    masks = {}

    for name, (lat0, lat1, lon0, lon1) in REGIONS.items():
        lat_ok = (lat >= lat0) & (lat <= lat1)

        if lon0 <= lon1:
            lon_ok = (lon2 >= lon0) & (lon2 <= lon1)
        else:
            lon_ok = (lon2 >= lon0) | (lon2 <= lon1)

        mask = lat_ok[:, None] & lon_ok[None, :]

        # Approximate grid-cell area weighting for regular lat/lon grid.
        area = np.cos(np.deg2rad(lat))[:, None]

        masks[name] = (mask, area)

    return masks


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

if len(sys.argv) != 2:
    raise SystemExit(
        f"usage: {Path(sys.argv[0]).name} MONTH\n"
        "example: reduce_era5_solar_month.py 01"
    )

TARGET_MONTH = int(sys.argv[1])

if not 1 <= TARGET_MONTH <= 12:
    raise SystemExit("MONTH must be 01..12")

ym = f"{YEAR}{TARGET_MONTH:02d}"

root = Path(__file__).resolve().parents[1]
raw = root / "raw_solar"
outdir = root / "processed"
outdir.mkdir(parents=True, exist_ok=True)

month_dir = raw / ym

if not month_dir.exists():
    raise RuntimeError(f"missing {month_dir}")

# Analysis files.
u10_path = next(month_dir.glob("*_165_10u.*.nc"))
v10_path = next(month_dir.glob("*_166_10v.*.nc"))
t2m_path = next(month_dir.glob("*_167_2t.*.nc"))

# Radiation needs current month plus preceding archive tail.
prev = (
    pd.Timestamp(f"{YEAR}-{TARGET_MONTH:02d}-01", tz="UTC")
    - pd.offsets.MonthBegin(1)
)
prev_dir = raw / prev.strftime("%Y%m")

ssrd_paths = sorted(prev_dir.glob("*_169_ssrd.*.nc")) + \
             sorted(month_dir.glob("*_169_ssrd.*.nc"))

fdir_paths = sorted(prev_dir.glob("*_021_fdir.*.nc")) + \
             sorted(month_dir.glob("*_021_fdir.*.nc"))

if not ssrd_paths:
    raise RuntimeError("no SSRD files found")

if not fdir_paths:
    raise RuntimeError("no FDIR files found")

print(f"Month: {ym}")
print("SSRD files:")
for p in ssrd_paths:
    print(" ", p)

print("FDIR files:")
for p in fdir_paths:
    print(" ", p)


# Establish analysis grid/time.
with Dataset(t2m_path) as ds:
    lat_all = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
    lon_all = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
    times = read_analysis_times(ds)

expected = pd.date_range(
    f"{YEAR}-{TARGET_MONTH:02d}-01 00:00",
    periods=len(times),
    freq="h",
    tz="UTC",
)

if not times.equals(expected):
    raise RuntimeError(
        "analysis chronology is not the expected continuous calendar month"
    )

nhours = len(times)

print(f"Analysis hours: {nhours}")
print(f"First: {times[0]}")
print(f"Last:  {times[-1]}")
print(f"Grid:  {len(lat_all)} x {len(lon_all)}")


# Verify analysis files align.
for p, expected_var in [
    (u10_path, "VAR_10U"),
    (v10_path, "VAR_10V"),
    (t2m_path, "VAR_2T"),
]:
    with Dataset(p) as ds:
        t = read_analysis_times(ds)
        if not t.equals(times):
            raise RuntimeError(f"time mismatch: {p}")
        if expected_var not in ds.variables:
            raise RuntimeError(f"missing {expected_var}: {p}")


# Build radiation index.
ssrd_map = radiation_hour_map(ssrd_paths, "SSRD")
fdir_map = radiation_hour_map(fdir_paths, "FDIR")

missing_ssrd = [t for t in times if t not in ssrd_map]
missing_fdir = [t for t in times if t not in fdir_map]

if missing_ssrd:
    raise RuntimeError(
        f"missing SSRD hours: first={missing_ssrd[:10]}"
    )

if missing_fdir:
    raise RuntimeError(
        f"missing FDIR hours: first={missing_fdir[:10]}"
    )

print("Radiation chronology: complete")


# Accumulators: area-weighted cell CF.
region_sum = {
    name: np.zeros(nhours, dtype=np.float64)
    for name in REGIONS
}

region_weight = {
    name: 0.0
    for name in REGIONS
}


# Keep files open during processing.
rad_cache = {}

with (
    Dataset(u10_path) as ds_u,
    Dataset(v10_path) as ds_v,
    Dataset(t2m_path) as ds_t
):

    uvar = ds_u.variables["VAR_10U"]
    vvar = ds_v.variables["VAR_10V"]
    tvar = ds_t.variables["VAR_2T"]

    for y0 in range(0, len(lat_all), LAT_CHUNK):
        y1 = min(y0 + LAT_CHUNK, len(lat_all))

        lat = lat_all[y0:y1]
        lon = norm_lon(lon_all)

        print(
            f"Latitude rows {y0:3d}:{y1:3d} "
            f"({lat[0]:7.2f} to {lat[-1]:7.2f})",
            flush=True,
        )

        masks = region_masks(lat, lon)

        # Calculate each region's fixed denominator once.
        for name, (mask, area_lat) in masks.items():
            weights = np.broadcast_to(area_lat, mask.shape)
            region_weight[name] += np.sum(weights[mask])

        # Process one day at a time.
        for t0 in range(0, nhours, 24):
            t1 = min(t0 + 24, nhours)
            nt = t1 - t0

            chunk_times = times[t0:t1]

            # Midpoint of hourly radiation interval for solar geometry.
            midpoint = chunk_times + pd.Timedelta(minutes=30)

            # Analysis fields.
            u10 = np.asarray(
                uvar[t0:t1, y0:y1, :],
                dtype=np.float32,
            )

            v10 = np.asarray(
                vvar[t0:t1, y0:y1, :],
                dtype=np.float32,
            )

            temp_air = np.asarray(
                tvar[t0:t1, y0:y1, :],
                dtype=np.float32,
            ) - 273.15

            wind10 = np.hypot(u10, v10)

            del u10, v10

            # Radiation arrays for this block.
            ghi = np.empty(
                (nt, y1 - y0, len(lon_all)),
                dtype=np.float32,
            )

            dir_h = np.empty_like(ghi)

            for kk, ts in enumerate(chunk_times):
                spath, sii, sjj = ssrd_map[ts]
                fpath, fii, fjj = fdir_map[ts]

                sds = open_cached(rad_cache, spath)
                fds = open_cached(rad_cache, fpath)

                # J/m2 over one hour -> mean W/m2.
                ghi[kk] = (
                    np.asarray(
                        sds.variables["SSRD"][
                            sii, sjj, y0:y1, :
                        ],
                        dtype=np.float32,
                    )
                    / 3600.0
                )

                dir_h[kk] = (
                    np.asarray(
                        fds.variables["FDIR"][
                            fii, fjj, y0:y1, :
                        ],
                        dtype=np.float32,
                    )
                    / 3600.0
                )

            # Small numerical negatives are nonphysical.
            np.maximum(ghi, 0.0, out=ghi)
            np.maximum(dir_h, 0.0, out=dir_h)

            # Direct horizontal cannot physically exceed GHI by a
            # meaningful amount. Clip minor reanalysis inconsistencies.
            dir_h = np.minimum(dir_h, ghi)

            # Solar position over the chunk.
            zenith, solar_azimuth = solar_position_vectorized(
                midpoint,
                lat,
                lon,
            )

            cosz = np.cos(np.deg2rad(zenith))

            # Convert direct horizontal to DNI.
            #
            # Near the horizon the division is unstable and contributes
            # negligibly to PV production, so use zero below cos(z)=0.065
            # (~86.3 degree zenith).
            dni = np.zeros_like(ghi, dtype=np.float32)

            good_sun = cosz > 0.065

            np.divide(
                dir_h,
                cosz,
                out=dni,
                where=good_sun,
            )

            # Guard against numerical/reanalysis spikes.
            np.clip(dni, 0.0, 1400.0, out=dni)

            dhi = ghi - dir_h
            np.maximum(dhi, 0.0, out=dhi)

            # Fixed tilt = |latitude|; face equator.
            tilt = np.abs(lat)[None, :, None]

            surface_azimuth = np.where(
                lat >= 0.0,
                180.0,
                0.0,
            )[None, :, None]

            # Extraterrestrial DNI varies with time only.
            dni_extra_1d = np.asarray(
                pvlib.irradiance.get_extra_radiation(midpoint),
                dtype=np.float64,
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

            poa_global = np.asarray(
                poa["poa_global"],
                dtype=np.float32,
            )

            np.nan_to_num(
                poa_global,
                copy=False,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            np.maximum(
                poa_global,
                0.0,
                out=poa_global,
            )

            # SAM NOCT cell temperature.
            #
            # Default parameters represent a common open-rack reference
            # module. This is a standardized chronology model, not a
            # reconstruction of each site's actual PV technology.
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

            # PVWatts DC.
            pdc = pvlib.pvsystem.pvwatts_dc(
                effective_irradiance=poa_global,
                temp_cell=temp_cell,
                pdc0=PDC0,
                gamma_pdc=GAMMA_PDC,
                temp_ref=TEMP_REF,
            )

            # PVWatts AC conversion.
            pac = pvlib.inverter.pvwatts(
                pdc=pdc,
                pdc0=PDC0_INV,
                eta_inv_nom=ETA_INV_NOM,
                eta_inv_ref=ETA_INV_REF,
            )

            cf = np.asarray(pac, dtype=np.float32)

            np.nan_to_num(
                cf,
                copy=False,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            np.clip(cf, 0.0, 1.0, out=cf)

            # Regional area-weighted aggregation.
            for name, (mask, area_lat) in masks.items():
                if not mask.any():
                    continue

                weights = np.broadcast_to(
                    area_lat,
                    mask.shape,
                )

                for k in range(nt):
                    region_sum[name][t0 + k] += np.sum(
                        cf[k][mask] * weights[mask]
                    )

            # Explicitly release the largest block arrays.
            del (
                wind10,
                temp_air,
                ghi,
                dir_h,
                zenith,
                solar_azimuth,
                cosz,
                dni,
                dhi,
                poa,
                poa_global,
                temp_cell,
                pdc,
                pac,
                cf,
            )


for ds in rad_cache.values():
    ds.close()


# Final regional CF.
result = pd.DataFrame(
    {"timestamp": times.tz_convert(None)}
)

for name in REGIONS:
    if region_weight[name] <= 0:
        raise RuntimeError(f"zero regional weight: {name}")

    cf = region_sum[name] / region_weight[name]

    if not np.all(np.isfinite(cf)):
        raise RuntimeError(f"nonfinite output: {name}")

    if np.min(cf) < -1e-9 or np.max(cf) > 1.000001:
        raise RuntimeError(
            f"CF out of bounds for {name}: "
            f"{np.min(cf)}, {np.max(cf)}"
        )

    result[f"solar_cf_{name}"] = cf


outfile = outdir / f"era5-solar-cf-{ym}.csv"
result.to_csv(outfile, index=False)


print()
print("=" * 72)
print("SOLAR MONTH COMPLETE")
print("=" * 72)
print("Rows:", len(result))
print("First:", result["timestamp"].iloc[0])
print("Last: ", result["timestamp"].iloc[-1])
print("Output:", outfile)
print()

for name in REGIONS:
    x = result[f"solar_cf_{name}"]

    print(
        f"{name:16s} "
        f"mean={x.mean():.5f} "
        f"min={x.min():.5f} "
        f"max={x.max():.5f}"
    )
