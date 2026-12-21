#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date

RAW_DIR = Path("raw")
OUT_DIR = Path("processed")
OUT_DIR.mkdir(exist_ok=True)

REGIONS = {
    "NA_west":        (25, 55, -130, -100),
    "NA_central":     (25, 55, -100,  -75),
    "NA_east":        (25, 55,  -75,  -55),
    "SA_north":      (-15, 15,  -85,  -35),
    "SA_south":      (-55,-15,  -80,  -35),
    "Europe_west":    (35, 65,  -15,   15),
    "Europe_east":    (35, 65,   15,   45),
    "Africa_north":   (15, 38,  -20,   40),
    "Africa_south":  (-35, 15,   10,   50),
    "India":           (5, 35,   65,   90),
    "EastAsia":       (20, 55,   90,  145),
    "SEAsia":        (-10, 20,   95,  140),
    "Australia":     (-45,-10,  110,  155),
    "MiddleEast":     (10, 40,   35,   65),
}

WIND_LAT_CHUNK = 60
SOLAR_LAT_CHUNK = 90


def lon360(lon):
    return lon % 360


def read_times(nc, variable="time"):
    t = nc.variables[variable]
    dates = num2date(
        t[:],
        units=t.units,
        calendar=getattr(t, "calendar", "standard"),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return pd.DatetimeIndex(dates)


def build_lon_masks(lon):
    masks = {}
    for name, bounds in REGIONS.items():
        _, _, lon_min, lon_max = bounds
        lon_min = lon360(lon_min)
        lon_max = lon360(lon_max)
        if lon_min <= lon_max:
            masks[name] = (lon >= lon_min) & (lon <= lon_max)
        else:
            masks[name] = (lon >= lon_min) | (lon <= lon_max)
    return masks


def reduce_wind(u_path, v_path):
    print("\nOpening wind files:")
    print(f"  {u_path.name}")
    print(f"  {v_path.name}")

    with Dataset(u_path) as u_nc, Dataset(v_path) as v_nc:
        lat = np.asarray(u_nc.variables["latitude"][:])
        lon = np.asarray(u_nc.variables["longitude"][:])
        times = read_times(u_nc)

        u_var = u_nc.variables["VAR_100U"]
        v_var = v_nc.variables["VAR_100V"]

        nt = len(times)
        sums = {name: np.zeros(nt, dtype=np.float64) for name in REGIONS}
        weightsums = {name: np.zeros(nt, dtype=np.float64) for name in REGIONS}
        lon_masks = build_lon_masks(lon)

        for lat0 in range(0, len(lat), WIND_LAT_CHUNK):
            lat1 = min(lat0 + WIND_LAT_CHUNK, len(lat))
            print(f"  wind latitude rows {lat0}:{lat1}")

            chunk_lat = lat[lat0:lat1]
            u = np.asarray(u_var[:, lat0:lat1, :], dtype=np.float32)
            v = np.asarray(v_var[:, lat0:lat1, :], dtype=np.float32)
            speed = np.hypot(u, v)

            for name, bounds in REGIONS.items():
                lat_min, lat_max, _, _ = bounds
                local_lat_mask = (chunk_lat >= lat_min) & (chunk_lat <= lat_max)
                if not np.any(local_lat_mask):
                    continue

                local_lon_mask = lon_masks[name]
                block = speed[:, local_lat_mask, :][:, :, local_lon_mask]

                region_lats = chunk_lat[local_lat_mask]
                w = np.cos(np.deg2rad(region_lats))
                weighted = block * w[None, :, None]

                sums[name] += np.nansum(weighted, axis=(1, 2))
                weightsums[name] += (
                    np.isfinite(block) * w[None, :, None]
                ).sum(axis=(1, 2))

            del u, v, speed

        results = {}
        for name in REGIONS:
            if np.any(weightsums[name] == 0):
                raise RuntimeError(f"Zero wind weights encountered for region {name}")
            results[f"wind_{name}"] = (
                sums[name] / weightsums[name]
            ).astype(np.float32)

    return times, results


def reduce_ssrd_file(path):
    print("\nOpening solar file:")
    print(f"  {path.name}")

    with Dataset(path) as nc:
        lat = np.asarray(nc.variables["latitude"][:])
        lon = np.asarray(nc.variables["longitude"][:])

        init_var = nc.variables["forecast_initial_time"]
        init_times = num2date(
            init_var[:],
            units=init_var.units,
            calendar=getattr(init_var, "calendar", "standard"),
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )

        forecast_hours = np.asarray(nc.variables["forecast_hour"][:])
        ssrd_var = nc.variables["SSRD"]

        timestamps = pd.DatetimeIndex([
            pd.Timestamp(init) + pd.Timedelta(hours=int(fh))
            for init in init_times
            for fh in forecast_hours
        ])

        ninit = len(init_times)
        nfh = len(forecast_hours)

        sums = {
            name: np.zeros((ninit, nfh), dtype=np.float64)
            for name in REGIONS
        }
        weightsums = {
            name: np.zeros((ninit, nfh), dtype=np.float64)
            for name in REGIONS
        }
        lon_masks = build_lon_masks(lon)

        for lat0 in range(0, len(lat), SOLAR_LAT_CHUNK):
            lat1 = min(lat0 + SOLAR_LAT_CHUNK, len(lat))
            print(f"  solar latitude rows {lat0}:{lat1}")

            chunk_lat = lat[lat0:lat1]
            raw = np.asarray(
                ssrd_var[:, :, lat0:lat1, :],
                dtype=np.float32
            )
            irradiance = raw / 3600.0

            for name, bounds in REGIONS.items():
                lat_min, lat_max, _, _ = bounds
                local_lat_mask = (chunk_lat >= lat_min) & (chunk_lat <= lat_max)
                if not np.any(local_lat_mask):
                    continue

                local_lon_mask = lon_masks[name]
                block = irradiance[
                    :,
                    :,
                    local_lat_mask,
                    :
                ][:, :, :, local_lon_mask]

                region_lats = chunk_lat[local_lat_mask]
                w = np.cos(np.deg2rad(region_lats))
                weighted = block * w[None, None, :, None]

                sums[name] += np.nansum(weighted, axis=(2, 3))
                weightsums[name] += (
                    np.isfinite(block) * w[None, None, :, None]
                ).sum(axis=(2, 3))

            del raw, irradiance

        pieces = {}
        for name in REGIONS:
            if np.any(weightsums[name] == 0):
                raise RuntimeError(f"Zero solar weights encountered for region {name}")
            regional = sums[name] / weightsums[name]
            pieces[f"solar_{name}"] = regional.reshape(-1).astype(np.float32)

    frame = pd.DataFrame(pieces, index=timestamps)
    frame = frame.groupby(level=0).mean().sort_index()
    return frame


def main(month):
    month = str(month).zfill(2)

    if month not in {f"{m:02d}" for m in range(1, 13)}:
        raise ValueError("Month must be 01 through 12")

    ym = f"2025{month}"
    print(f"\nReducing ERA5 {ym}")

    u_files = list(RAW_DIR.glob(f"*228_246_100u*{ym}*.nc"))
    v_files = list(RAW_DIR.glob(f"*228_247_100v*{ym}*.nc"))

    if len(u_files) != 1:
        raise RuntimeError(
            f"Expected exactly one 100u file for {ym}; found {len(u_files)}"
        )
    if len(v_files) != 1:
        raise RuntimeError(
            f"Expected exactly one 100v file for {ym}; found {len(v_files)}"
        )

    solar_files = sorted(RAW_DIR.glob(f"*128_169_ssrd*{ym}*.nc"))
    if not solar_files:
        raise RuntimeError(f"No SSRD files found for {ym}")

    wind_times, wind_results = reduce_wind(u_files[0], v_files[0])
    wind = pd.DataFrame(wind_results, index=wind_times)

    solar_parts = [reduce_ssrd_file(path) for path in solar_files]
    solar = pd.concat(solar_parts)
    solar = solar.groupby(level=0).mean().sort_index()

    start = pd.Timestamp(f"2025-{month}-01 00:00")
    if month == "12":
        end = pd.Timestamp("2026-01-01 00:00")
    else:
        end = start + pd.offsets.MonthBegin(1)

    wind = wind[(wind.index >= start) & (wind.index < end)]
    solar = solar[(solar.index >= start) & (solar.index < end)]

    result = wind.join(solar, how="outer").sort_index()
    result.index.name = "timestamp"

    expected_hours = len(
        pd.date_range(start=start, end=end, inclusive="left", freq="h")
    )
    missing_cells = int(result.isna().sum().sum())

    print("\nChecks:")
    print(f"  expected hours: {expected_hours}")
    print(f"  output hours:   {len(result)}")
    print(f"  missing cells:  {missing_cells}")

    if len(result) != expected_hours:
        raise RuntimeError(
            f"Unexpected hourly row count: {len(result)} vs expected {expected_hours}"
        )
    if missing_cells != 0:
        raise RuntimeError(f"Missing values found: {missing_cells}")

    out_path = OUT_DIR / f"era5-reduced-{ym}.csv"
    result.to_csv(out_path, float_format="%.6f")

    print("\nWrote:")
    print(f"  {out_path}")
    print(f"  {out_path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage: python reduce_era5_monthly_fast.py MM\n"
            "Example: python reduce_era5_monthly_fast.py 02"
        )
        sys.exit(1)

    main(sys.argv[1])
