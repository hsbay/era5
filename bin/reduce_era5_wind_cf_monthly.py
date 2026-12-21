#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import csv
import sys

import numpy as np
from netCDF4 import Dataset, num2date


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw"
OUT_DIR = ROOT / "processed"
OUT_DIR.mkdir(exist_ok=True)


REGIONS = {
    "NA_west":       (25, 55, -130, -100),
    "NA_central":    (25, 55, -100,  -75),
    "NA_east":       (25, 55,  -75,  -55),
    "SA_north":     (-15, 15,  -85,  -35),
    "SA_south":     (-55,-15,  -80,  -35),
    "Europe_west":   (35, 65,  -15,   15),
    "Europe_east":   (35, 65,   15,   45),
    "Africa_north":  (15, 38,  -20,   40),
    "Africa_south": (-35, 15,   10,   50),
    "India":          (5, 35,   65,   90),
    "EastAsia":      (20, 55,   90,  145),
    "SEAsia":       (-10, 20,   95,  140),
    "Australia":    (-45,-10,  110,  155),
    "MiddleEast":    (10, 40,   35,   65),
}


WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0

# Keep memory well below your 16 GB RAM.
LAT_CHUNK = 20


def lon360(x):
    return x % 360.0


def wind_capacity_factor(speed):
    speed = np.asarray(speed, dtype=np.float32)

    cf = np.zeros_like(speed, dtype=np.float32)

    ramp = (
        (speed >= WIND_CUT_IN)
        & (speed < WIND_RATED)
    )

    rated = (
        (speed >= WIND_RATED)
        & (speed < WIND_CUT_OUT)
    )

    denom = (
        WIND_RATED ** 3
        - WIND_CUT_IN ** 3
    )

    cf[ramp] = (
        speed[ramp] ** 3
        - WIND_CUT_IN ** 3
    ) / denom

    cf[rated] = 1.0

    return np.clip(cf, 0.0, 1.0)


def get_coord_var(nc, candidates):
    for name in candidates:
        if name in nc.variables:
            return np.asarray(nc.variables[name][:])
    raise RuntimeError(
        f"Could not find any coordinate variable from {candidates}. "
        f"Available: {list(nc.variables.keys())}"
    )


def get_data_var(nc, candidates):
    for name in candidates:
        if name in nc.variables:
            return nc.variables[name]

    # Fallback: identify a 3-D variable containing time/lat/lon dimensions.
    coord_names = {
        "time", "latitude", "longitude",
        "lat", "lon"
    }

    possible = []

    for name, var in nc.variables.items():
        if name in coord_names:
            continue
        if getattr(var, "ndim", 0) == 3:
            possible.append(name)

    if len(possible) == 1:
        print(
            f"Using inferred data variable {possible[0]}"
        )
        return nc.variables[possible[0]]

    raise RuntimeError(
        f"Could not identify data variable. "
        f"Tried {candidates}. "
        f"3-D candidates={possible}"
    )


def read_times(nc):
    if "time" not in nc.variables:
        raise RuntimeError(
            "No 'time' coordinate in NetCDF"
        )

    t = nc.variables["time"]

    dates = num2date(
        t[:],
        units=t.units,
        calendar=getattr(
            t,
            "calendar",
            "standard",
        ),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )

    return list(dates)


def build_lon_masks(lon):
    masks = {}

    for name, bounds in REGIONS.items():
        _, _, lon_min, lon_max = bounds

        lon_min = lon360(lon_min)
        lon_max = lon360(lon_max)

        if lon_min <= lon_max:
            mask = (
                (lon >= lon_min)
                & (lon <= lon_max)
            )
        else:
            mask = (
                (lon >= lon_min)
                | (lon <= lon_max)
            )

        masks[name] = mask

    return masks


def reduce_month(u_path, v_path):

    print()
    print("Opening:")
    print(" ", u_path)
    print(" ", v_path)

    with Dataset(u_path) as u_nc, Dataset(v_path) as v_nc:

        lat_u = get_coord_var(
            u_nc,
            ["latitude", "lat"],
        )
        lon_u = get_coord_var(
            u_nc,
            ["longitude", "lon"],
        )

        lat_v = get_coord_var(
            v_nc,
            ["latitude", "lat"],
        )
        lon_v = get_coord_var(
            v_nc,
            ["longitude", "lon"],
        )

        if not np.array_equal(lat_u, lat_v):
            raise RuntimeError(
                "100u and 100v latitude grids differ"
            )

        if not np.array_equal(lon_u, lon_v):
            raise RuntimeError(
                "100u and 100v longitude grids differ"
            )

        lat = lat_u
        lon = lon_u

        times_u = read_times(u_nc)
        times_v = read_times(v_nc)

        if len(times_u) != len(times_v):
            raise RuntimeError(
                "100u and 100v time lengths differ"
            )

        for a, b in zip(times_u, times_v):
            if a != b:
                raise RuntimeError(
                    "100u and 100v timestamps differ"
                )

        times = times_u
        nt = len(times)

        u_var = get_data_var(
            u_nc,
            ["VAR_100U", "u100", "100u"],
        )

        v_var = get_data_var(
            v_nc,
            ["VAR_100V", "v100", "100v"],
        )

        print()
        print("Dimensions:")
        print("  time:", nt)
        print("  lat: ", len(lat))
        print("  lon: ", len(lon))
        print("  u variable:", u_var.name)
        print("  v variable:", v_var.name)

        sums = {
            name: np.zeros(
                nt,
                dtype=np.float64,
            )
            for name in REGIONS
        }

        weight_sums = {
            name: np.zeros(
                nt,
                dtype=np.float64,
            )
            for name in REGIONS
        }

        lon_masks = build_lon_masks(lon)

        for lat0 in range(
            0,
            len(lat),
            LAT_CHUNK,
        ):
            lat1 = min(
                lat0 + LAT_CHUNK,
                len(lat),
            )

            print(
                f"  latitude rows "
                f"{lat0}:{lat1}"
            )

            chunk_lat = lat[lat0:lat1]

            # NetCDF slicing keeps memory bounded.
            u = np.asarray(
                u_var[:, lat0:lat1, :],
                dtype=np.float32,
            )

            v = np.asarray(
                v_var[:, lat0:lat1, :],
                dtype=np.float32,
            )

            speed = np.hypot(u, v)

            # CRITICAL FIX:
            # apply turbine curve BEFORE
            # geographical aggregation.
            cell_cf = wind_capacity_factor(
                speed
            )

            for name, bounds in REGIONS.items():

                lat_min, lat_max, _, _ = bounds

                lat_mask = (
                    (chunk_lat >= lat_min)
                    & (chunk_lat <= lat_max)
                )

                if not np.any(lat_mask):
                    continue

                lon_mask = lon_masks[name]

                block = cell_cf[
                    :,
                    lat_mask,
                    :
                ][:, :, lon_mask]

                region_lats = (
                    chunk_lat[lat_mask]
                )

                # Approximate ERA5 grid-cell area
                # weighting.
                lat_weights = np.cos(
                    np.deg2rad(region_lats)
                ).astype(np.float64)

                valid = np.isfinite(block)

                weighted = (
                    block
                    * lat_weights[
                        None,
                        :,
                        None
                    ]
                )

                sums[name] += np.nansum(
                    weighted,
                    axis=(1, 2),
                )

                weight_sums[name] += np.sum(
                    valid
                    * lat_weights[
                        None,
                        :,
                        None
                    ],
                    axis=(1, 2),
                )

            del u
            del v
            del speed
            del cell_cf

        results = {}

        for name in REGIONS:

            if np.any(
                weight_sums[name] <= 0
            ):
                raise RuntimeError(
                    f"Zero regional weights "
                    f"for {name}"
                )

            cf = (
                sums[name]
                / weight_sums[name]
            )

            if not np.all(
                np.isfinite(cf)
            ):
                raise RuntimeError(
                    f"Non-finite capacity "
                    f"factor for {name}"
                )

            if (
                np.min(cf) < -1e-8
                or np.max(cf) > 1.00000001
            ):
                raise RuntimeError(
                    f"CF outside [0,1] "
                    f"for {name}"
                )

            results[name] = cf

    return times, results


def write_csv(path, times, results):

    names = list(REGIONS.keys())

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            ["timestamp"]
            + [
                f"wind_cf_{name}"
                for name in names
            ]
        )

        for i, t in enumerate(times):

            writer.writerow(
                [
                    t.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                ]
                + [
                    f"{results[name][i]:.8f}"
                    for name in names
                ]
            )


def main(month):

    month = str(month).zfill(2)

    if month not in {
        f"{m:02d}"
        for m in range(1, 13)
    }:
        raise RuntimeError(
            "Month must be 01..12"
        )

    ym = f"2025{month}"

    u_files = sorted(
        RAW_DIR.glob(
            f"*228_246_100u*{ym}*.nc"
        )
    )

    v_files = sorted(
        RAW_DIR.glob(
            f"*228_247_100v*{ym}*.nc"
        )
    )

    if len(u_files) != 1:
        raise RuntimeError(
            f"Expected one 100u "
            f"file for {ym}, "
            f"found {len(u_files)}"
        )

    if len(v_files) != 1:
        raise RuntimeError(
            f"Expected one 100v "
            f"file for {ym}, "
            f"found {len(v_files)}"
        )

    times, results = reduce_month(
        u_files[0],
        v_files[0],
    )

    print()
    print("Regional mean capacity factors:")

    for name in REGIONS:
        values = results[name]

        print(
            f"  {name:20s} "
            f"mean={np.mean(values):.5f} "
            f"min={np.min(values):.5f} "
            f"max={np.max(values):.5f}"
        )

    out = (
        OUT_DIR
        / f"era5-wind-cf-{ym}.csv"
    )

    write_csv(
        out,
        times,
        results,
    )

    print()
    print("Rows:", len(times))
    print("Wrote:", out)


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage: "
            "python3 "
            "bin/reduce_era5_wind_cf_monthly.py "
            "MM"
        )
        sys.exit(1)

    main(sys.argv[1])
