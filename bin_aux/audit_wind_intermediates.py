#!/usr/bin/env python3

import argparse
import calendar
from pathlib import Path

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


parser = argparse.ArgumentParser(
    description="Read-only annual ERA5 wind checkpoint audit"
)

parser.add_argument(
    "--root",
    type=Path,
    default=Path(__file__).resolve().parents[1],
    help="ERA5 workspace containing historical processed files",
)

parser.add_argument(
    "--technology",
    choices=["onshore", "offshore", "both"],
    default="both",
)

parser.add_argument(
    "--tolerance",
    type=float,
    default=1e-7,
)

args = parser.parse_args()
root = args.root.resolve()

require(args.tolerance > 0, "Invalid tolerance")

SHAPE = (721, 1440)
YEAR = 2025
HOURS = 8760


def grid_indices(df):
    lat = df["latitude"].to_numpy(dtype=np.float64)
    lon = df["longitude"].to_numpy(dtype=np.float64)

    y = np.rint((90.0 - lat) * 4).astype(np.int64)

    # ERA5 longitude grid: 0 through 359.75 degrees.
    x = np.rint(np.mod(lon, 360.0) * 4).astype(np.int64)
    x %= 1440

    require(np.all((y >= 0) & (y < 721)),
            "Latitude outside grid")

    require(np.allclose(90.0 - y / 4.0, lat,
                        atol=1e-8, rtol=0),
            "Latitude grid mismatch")

    require(np.allclose(x / 4.0, np.mod(lon, 360.0),
                        atol=1e-8, rtol=0),
            "Longitude grid mismatch")

    return y, x


def compare(label, calculated, reference, tolerance):
    calculated = np.asarray(calculated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    require(calculated.shape == reference.shape,
            f"{label}: shape mismatch")

    require(np.isfinite(calculated).all(),
            f"{label}: non-finite reconstructed values")

    require(np.isfinite(reference).all(),
            f"{label}: non-finite reference values")

    error = np.abs(calculated - reference)
    maximum = float(error.max())
    mean = float(error.mean())
    failures = int(np.count_nonzero(error > tolerance))

    print(f"\n{label}")
    print(f"  Values compared:       {error.size:,}")
    print(f"  Maximum absolute error: {maximum:.12e}")
    print(f"  Mean absolute error:    {mean:.12e}")
    print(f"  Tolerance:              {tolerance:.12e}")
    print(f"  Values outside tolerance: {failures:,}")
    print(f"  Result: {'PASS' if failures == 0 else 'FAIL'}")

    return failures == 0


def audit(technology):

    offshore = technology == "offshore"

    if offshore:
        folder = root / "processed_wind_weo_offshore_siting"
        checkpoint_dir = folder / "cell_checkpoints"
        pattern = "offshore-cell-resource-{ym}.npz"
        reference_path = (
            folder / "weo-wind-offshore-cell-annual-2025.csv.gz"
        )
    else:
        folder = root / "processed_wind_weo"
        checkpoint_dir = folder / "monthly"
        pattern = "weo-wind-cell-accum-{ym}.npz"
        reference_path = (
            folder / "weo-wind-cell-annual-2025.csv.gz"
        )

    print("\n" + "=" * 72)
    print(f"ANNUAL {technology.upper()} WIND AUDIT")
    print("=" * 72)

    reference = pd.read_csv(reference_path)
    require(len(reference) > 0, "Empty annual reference")

    y, x = grid_indices(reference)

    print("Annual reference rows:", len(reference))
    print("Unique grid cells:", len(set(zip(y, x))))

    count = np.zeros(SHAPE, dtype=np.uint64)
    cf_sum = np.zeros(SHAPE, dtype=np.float64)

    if offshore:
        speed_sum = np.zeros(SHAPE, dtype=np.float64)
    else:
        cf_min = np.full(SHAPE, np.inf, dtype=np.float64)
        cf_max = np.full(SHAPE, -np.inf, dtype=np.float64)

    for month in range(1, 13):
        ym = f"{YEAR}{month:02d}"
        hours = calendar.monthrange(YEAR, month)[1] * 24

        path = checkpoint_dir / pattern.format(ym=ym)

        with np.load(path, allow_pickle=False) as z:

            if offshore:
                n = z["count"]
                s = z["cf_sum"]
                speed = z["speed_sum"]

                require(str(z["year_month"].item()) == ym,
                        f"{ym}: checkpoint month mismatch")

                require(speed.shape == SHAPE,
                        f"{ym}: wind speed shape mismatch")
            else:
                n = z["cell_count"]
                s = z["cell_sum"]
                lo = z["cell_min"]
                hi = z["cell_max"]

                require(lo.shape == SHAPE and hi.shape == SHAPE,
                        f"{ym}: extrema shape mismatch")

            require(n.shape == SHAPE and s.shape == SHAPE,
                    f"{ym}: checkpoint shape mismatch")

            require(np.issubdtype(n.dtype, np.integer),
                    f"{ym}: non-integer observation counts")

            require(np.all((n >= 0) & (n <= hours)),
                    f"{ym}: invalid observation counts")

            valid = n > 0

            require(np.isfinite(s[valid]).all(),
                    f"{ym}: non-finite CF sums")

            require(np.all(s[valid] >= -1e-8),
                    f"{ym}: negative CF sums")

            require(np.all(s[valid] <= n[valid] + 1e-6),
                    f"{ym}: CF sums exceed valid hours")

            count += n.astype(np.uint64)
            cf_sum[valid] += s[valid]

            if offshore:
                require(np.isfinite(speed[valid]).all(),
                        f"{ym}: non-finite wind speed sums")

                require(np.all(speed[valid] >= 0),
                        f"{ym}: negative wind speed sums")

                speed_sum[valid] += speed[valid]

            else:
                require(np.isfinite(lo[valid]).all(),
                        f"{ym}: non-finite minima")

                require(np.isfinite(hi[valid]).all(),
                        f"{ym}: non-finite maxima")

                require(np.all(lo[valid] >= -1e-8),
                        f"{ym}: negative minimum CF")

                require(np.all(hi[valid] <= 1 + 1e-8),
                        f"{ym}: maximum CF exceeds one")

                require(np.all(lo[valid] <= hi[valid]),
                        f"{ym}: inverted extrema")

                cf_min[valid] = np.minimum(
                    cf_min[valid], lo[valid]
                )

                cf_max[valid] = np.maximum(
                    cf_max[valid], hi[valid]
                )

            print(
                f"{ym}: hours={hours}, "
                f"active cells={np.count_nonzero(valid):,}, "
                f"reference cells with full coverage="
                f"{np.count_nonzero(n[y, x] == hours):,}"
                f"/{len(reference):,}"
            )

    annual_count = count[y, x]

    require(np.all(annual_count > 0),
            "Reference cell has no valid observations")

    require(np.all(annual_count <= HOURS),
            "Annual count exceeds 8760")

    results = []

    results.append(compare(
        "Valid annual hours",
        annual_count,
        reference["valid_hours"],
        0,
    ))

    results.append(compare(
        "Annual mean capacity factor",
        cf_sum[y, x] / annual_count,
        reference["mean_cell_cf"],
        args.tolerance,
    ))

    if offshore:
        results.append(compare(
            "Annual mean wind speed at 100 m",
            speed_sum[y, x] / annual_count,
            reference["mean_wind_speed_100m_mps"],
            args.tolerance,
        ))
    else:
        results.append(compare(
            "Annual minimum capacity factor",
            cf_min[y, x],
            reference["min_cell_cf"],
            args.tolerance,
        ))

        results.append(compare(
            "Annual maximum capacity factor",
            cf_max[y, x],
            reference["max_cell_cf"],
            args.tolerance,
        ))

    print("\nReference rows with full annual coverage:",
          f"{np.count_nonzero(annual_count == HOURS):,}",
          "/", f"{len(reference):,}")

    passed = all(results)

    print(
        f"\n{technology.upper()} ANNUAL RECONSTRUCTION:",
        "PASS" if passed else "FAIL"
    )

    return passed


technologies = (
    ["onshore", "offshore"]
    if args.technology == "both"
    else [args.technology]
)

results = [audit(t) for t in technologies]

print("\n" + "=" * 72)
print("OVERALL WIND CHECKPOINT AUDIT:",
      "PASS" if all(results) else "FAIL")
print("No files written or modified.")
print("Raw NetCDF files not accessed.")

raise SystemExit(0 if all(results) else 1)
