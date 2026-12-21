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
    description="Read-only ERA5 solar intermediate reconstruction audit"
)
parser.add_argument("--month", type=int, default=1)
parser.add_argument("--chunk", type=int, default=24)
parser.add_argument("--tolerance", type=float, default=1e-6)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--tpss-root", type=Path, required=True)
args = parser.parse_args()

require(1 <= args.month <= 12, "Invalid month")
require(args.chunk > 0, "Invalid chunk size")

root = args.root.expanduser().resolve()
tpss = args.tpss_root.expanduser().resolve()

ym = f"2025{args.month:02d}"
hours = calendar.monthrange(2025, args.month)[1] * 24

array_path = (
    root / "processed_solar_weo/monthly"
    / f"solar-land-cf-u16-{ym}.npy"
)

reference_path = (
    tpss / "config/era5_resource"
    / "weo-solar-siting-hourly-2025-expanded.csv"
)

direct_path = (
    root / "processed_solar_weo/monthly"
    / f"weo-solar-hourly-{ym}.csv"
)

weight_paths = [
    root / "processed_solar_weo_siting"
    / "siting-envelope-weights-2025.npz",

    root / "processed_fine_solar_weo"
    / "siting-envelope-weights-2025.npz",
]

print(f"\nERA5 solar reconstruction audit: {ym}")
print("=" * 70)

# Read-only memory mapping.
arr = np.load(
    array_path,
    mmap_mode="r",
    allow_pickle=False,
)

require(arr.ndim == 2, "Expected two-dimensional array")
require(arr.dtype == np.uint16, "Unexpected CF encoding")
require(arr.shape[0] == hours, "Incorrect monthly hours")

print("Cell array:", arr.shape, arr.dtype)

# Canonical hourly reference.
reference = pd.read_csv(
    reference_path,
    parse_dates=["timestamp"],
)

reference = reference.loc[
    reference["timestamp"].dt.month == args.month
].reset_index(drop=True)

expected = pd.date_range(
    f"2025-{args.month:02d}-01",
    periods=hours,
    freq="h",
)

require(
    pd.DatetimeIndex(reference["timestamp"]).equals(expected),
    "Canonical chronology mismatch",
)

results = []
reconstructed_top100 = {}
all_profiles = set()

for weight_path in weight_paths:

    print(f"\nWeights: {weight_path.parent.name}")

    with np.load(weight_path, allow_pickle=False) as z:
        weights = z["weights"]
        profiles = z["profiles"].astype(str).tolist()

    require(
        weights.shape == (len(profiles), arr.shape[1]),
        "Weight dimensions do not match cell array",
    )
    require(np.isfinite(weights).all(), "Non-finite weights")
    require(weights.min() >= 0, "Negative weights")
    require(len(set(profiles)) == len(profiles),
            "Duplicate profile labels")
    require(not all_profiles.intersection(profiles),
            "Overlap between original and fine profiles")

    all_profiles.update(profiles)

    sums = weights.sum(axis=1, dtype=np.float64)
    weight_error = np.max(np.abs(sums - 1.0))

    require(
        weight_error <= 2e-6,
        "Envelope weights are not normalized",
    )

    print("Profiles:", len(profiles))
    print(f"Maximum weight closure error: {weight_error:.3e}")

    require(
        set(profiles).issubset(reference.columns),
        "Missing canonical profile columns",
    )

    out = np.empty(
        (hours, len(profiles)),
        dtype=np.float32,
    )

    # Same decoding and aggregation as original builders.
    for t0 in range(0, hours, args.chunk):
        t1 = min(t0 + args.chunk, hours)

        block = np.asarray(
            arr[t0:t1, :],
            dtype=np.float32,
        )
        block /= np.float32(65535.0)

        out[t0:t1, :] = block @ weights.T

        del block

    require(np.isfinite(out).all(), "Non-finite reconstructed CF")
    require(out.min() >= -args.tolerance, "Negative CF")
    require(out.max() <= 1 + args.tolerance, "CF exceeds one")

    ref = reference[profiles].to_numpy(dtype=np.float64)
    diff = np.abs(out.astype(np.float64) - ref)

    print(f"Maximum absolute CF error: {diff.max():.10e}")
    print(f"Mean absolute CF error:    {diff.mean():.10e}")

    for i, profile in enumerate(profiles):
        results.append({
            "profile": profile,
            "max_abs_error": float(diff[:, i].max()),
            "mean_abs_error": float(diff[:, i].mean()),
        })

        if profile.endswith("_top100"):
            reconstructed_top100[profile] = out[:, i].copy()

    del weights, out, ref, diff

# Check full profile coverage.
canonical_profiles = set(reference.columns) - {"timestamp"}

require(
    all_profiles == canonical_profiles,
    "Reconstructed and canonical profile sets differ",
)

require(len(all_profiles) == 189, "Expected 189 profiles")

audit = pd.DataFrame(results)
audit = audit.sort_values("max_abs_error", ascending=False)

print("\nWorst ten canonical profile differences:")
print(audit.head(10).to_string(index=False))

# Independent comparison against direct reducer aggregation.
direct = pd.read_csv(direct_path, parse_dates=["timestamp"])

require(
    pd.DatetimeIndex(direct["timestamp"]).equals(expected),
    "Direct reducer chronology mismatch",
)

region_names = {
    "NA": "North America",
    "CSA": "Central and South America",
    "EUR": "Europe",
    "AFR": "Africa",
    "ME": "Middle East",
    "EUA": "Eurasia",
    "AP": "Asia Pacific",
}

print("\nDirect reducer top100 comparison:")
print("Available reducer columns:", list(direct.columns))

direct_errors = []

for profile, values in reconstructed_top100.items():
    prefix = profile.removesuffix("_top100")
    region = region_names.get(prefix, prefix)

    if region not in direct.columns:
        if prefix in direct.columns:
            region = prefix
        else:
            print(f"UNMAPPED: {profile}")
            continue

    error = np.max(np.abs(
        values.astype(np.float64)
        - direct[region].to_numpy(dtype=np.float64)
    ))

    direct_errors.append(float(error))
    print(f"{profile:25s} {error:.10e}")

print("\n" + "=" * 70)
print("Profiles reconstructed:", len(all_profiles))
print("Hourly observations:", hours)
print("CF values compared:", hours * len(all_profiles))
print("Maximum canonical error:", audit.max_abs_error.max())
print("Canonical tolerance:", args.tolerance)
print("Direct reducer regions compared:", len(direct_errors))

passed = audit.max_abs_error.max() <= args.tolerance

print("CANONICAL RECONSTRUCTION:", "PASS" if passed else "FAIL")
print("No files written or modified.")

raise SystemExit(0 if passed else 1)
