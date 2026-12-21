#!/usr/bin/env python3

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Prevent imported builders from creating bytecode files.
sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


parser = argparse.ArgumentParser(
    description="Read-only solar envelope weight reconstruction audit"
)

parser.add_argument(
    "--root",
    type=Path,
    default=Path(__file__).resolve().parents[1],
    help="ERA5 workspace containing historical intermediates",
)

parser.add_argument(
    "--tolerance",
    type=float,
    default=1e-10,
)

args = parser.parse_args()

root = args.root.expanduser().resolve()
companion = Path(__file__).resolve().parents[1]

require(args.tolerance > 0, "Invalid tolerance")


def load_builder(filename, name):
    path = companion / "bin" / filename

    require(path.is_file(), f"Missing builder: {path}")

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


original = load_builder(
    "build_era5_solar_weo_siting_envelopes_2025.py",
    "solar_original",
)

fine = load_builder(
    "build_era5_solar_weo_siting_envelopes_2025_newcols_only_fast.py",
    "solar_fine",
)

print("=" * 72)
print("SOLAR ENVELOPE WEIGHT RECONSTRUCTION AUDIT")
print("=" * 72)
print("Historical inputs:", root)
print("Production builders:", companion / "bin")

# ------------------------------------------------------------
# 1. Validate historical input arrays and geographic index.
# ------------------------------------------------------------

index, lookup_path, month_arrays, month_hourly = (
    original.load_and_validate_inputs(root)
)

require(len(index) == 249258, "Unexpected land cell count")

# Use the migrated companion geographic configuration.

companion_lookup = (
    companion / "config"
    / "era5-grid-weo-region-025-fractional.csv.gz"
)

require(companion_lookup.is_file(),
        "Missing companion geographic lookup")

print("\nLand cells:", len(index))
print("Monthly arrays:", len(month_arrays))
print("Geographic lookup:", companion_lookup)

# ------------------------------------------------------------
# 2. Reconstruct annual native-cell resource statistics.
# ------------------------------------------------------------

print("\nReconstructing annual native-cell CF:")

annual_cf, total_hours = original.annual_cell_means(
    month_arrays,
    len(index),
)

require(total_hours == 8760, "Annual chronology incomplete")

annual_path = (
    root / "processed_fine_solar_weo"
    / "weo-solar-cell-annual-2025.csv.gz"
)

historical = (
    pd.read_csv(annual_path)
    .sort_values("cell_id")
    .reset_index(drop=True)
)

require(len(historical) == len(index),
        "Historical annual cell count mismatch")

for col in ["cell_id", "grid_y", "grid_x"]:
    require(
        np.array_equal(
            historical[col].to_numpy(),
            index[col].to_numpy(),
        ),
        f"Historical cell alignment mismatch: {col}",
    )

for col in ["latitude", "longitude"]:
    require(
        np.allclose(
            historical[col].to_numpy(),
            index[col].to_numpy(),
            atol=1e-9,
            rtol=0,
        ),
        f"Historical coordinate mismatch: {col}",
    )

historical_cf = historical["annual_mean_cf"].to_numpy(
    dtype=np.float64
)

require(np.isfinite(historical_cf).all(),
        "Non-finite historical annual CF")

cf_error = np.abs(annual_cf - historical_cf)

annual_pass = bool(cf_error.max() <= args.tolerance)

print("\nAnnual native-cell CF comparison:")
print("Cells compared:", len(index))
print("Hours accumulated:", total_hours)
print(f"Maximum absolute error: {cf_error.max():.12e}")
print(f"Mean absolute error:    {cf_error.mean():.12e}")
print(f"Tolerance:              {args.tolerance:.12e}")
print("ANNUAL CELL CF:", "PASS" if annual_pass else "FAIL")

# ------------------------------------------------------------
# 3. Reconstruct geographic weights.
# ------------------------------------------------------------

print("\nReconstructing fractional geographic weights:")

region_weights = original.build_region_cell_weights(
    index,
    companion_lookup,
)

for region, (ids, weights) in region_weights.items():
    print(
        f"{region:28s} "
        f"cells={len(ids):7,d} "
        f"area_weight={weights.sum():.10f}"
    )

# ------------------------------------------------------------
# 4. Compare reconstructed envelope matrices.
# ------------------------------------------------------------

def audit_weights(
    label,
    builder,
    resource_cf,
    reference_path,
    expected_profiles,
):

    print("\n" + "=" * 72)
    print(label)
    print("=" * 72)

    dense, meta, thresholds = builder.build_envelope_weights(
        index,
        resource_cf,
        region_weights,
    )

    profiles = meta["profile"].astype(str).tolist()

    with np.load(reference_path, allow_pickle=False) as z:
        reference = z["weights"]
        reference_profiles = z["profiles"].astype(str).tolist()

    require(len(profiles) == expected_profiles,
            "Unexpected reconstructed profile count")

    require(len(reference_profiles) == expected_profiles,
            "Unexpected reference profile count")

    require(len(set(profiles)) == len(profiles),
            "Duplicate reconstructed profile names")

    require(len(set(reference_profiles)) == len(reference_profiles),
            "Duplicate reference profile names")

    require(set(profiles) == set(reference_profiles),
            "Profile name mismatch")

    # Align reference rows by profile name.

    positions = {
        name: i for i, name in enumerate(reference_profiles)
    }

    order = [positions[name] for name in profiles]

    if order != list(range(len(order))):
        reference = reference[order]

    require(dense.shape == reference.shape,
            "Weight matrix shape mismatch")

    require(np.isfinite(dense).all(),
            "Non-finite reconstructed weights")

    require(np.isfinite(reference).all(),
            "Non-finite historical weights")

    require(np.all(dense >= 0),
            "Negative reconstructed weights")

    require(np.all(reference >= 0),
            "Negative historical weights")

    exact = np.array_equal(dense, reference)

    max_error = 0.0
    total_error = 0.0
    changed_weights = 0
    outside_tolerance = 0
    membership_changes = 0
    worst_profiles = []

    # Compare one profile at a time to limit memory use.

    for i, name in enumerate(profiles):

        a = dense[i]
        b = reference[i]

        diff = np.abs(
            a.astype(np.float64)
            - b.astype(np.float64)
        )

        error = float(diff.max())

        changed = int(np.count_nonzero(a != b))

        membership = int(np.count_nonzero(
            (a > 0) != (b > 0)
        ))

        max_error = max(max_error, error)
        total_error += float(diff.sum())
        changed_weights += changed
        membership_changes += membership

        outside_tolerance += int(np.count_nonzero(
            diff > args.tolerance
        ))

        worst_profiles.append(
            (name, error, changed, membership)
        )

    sums = dense.sum(axis=1, dtype=np.float64)
    normalization_error = float(np.max(np.abs(sums - 1)))

    area_error = float(np.max(np.abs(
        thresholds["achieved_area_fraction"].to_numpy()
        - thresholds["target_area_fraction"].to_numpy()
    )))

    print("Profiles reconstructed:", len(profiles))
    print("Matrix shape:", dense.shape)
    print("Weights compared:", f"{dense.size:,}")
    print("Exact element equality:", exact)
    print("Changed weight entries:", f"{changed_weights:,}")
    print("Selected-cell membership changes:",
          f"{membership_changes:,}")
    print("Entries outside tolerance:",
          f"{outside_tolerance:,}")

    print(f"Maximum absolute error: {max_error:.12e}")
    print(f"Mean absolute error:    "
          f"{total_error / dense.size:.12e}")

    print(f"Maximum normalization error: "
          f"{normalization_error:.12e}")

    print(f"Maximum selected-area closure error: "
          f"{area_error:.12e}")

    print("\nWorst five profiles:")

    for name, error, changed, membership in sorted(
        worst_profiles,
        key=lambda row: row[1],
        reverse=True,
    )[:5]:

        print(
            f"{name:20s} "
            f"error={error:.12e} "
            f"changed={changed:,} "
            f"membership={membership:,}"
        )

    passed = (
        outside_tolerance == 0
        and membership_changes == 0
        and normalization_error <= 2e-6
        and area_error <= 1e-9
    )

    print("\nWEIGHT RECONSTRUCTION:",
          "PASS" if passed else "FAIL")

    return passed


# ------------------------------------------------------------
# 5. Original 91 envelopes.
# ------------------------------------------------------------

original_pass = audit_weights(
    "ORIGINAL SOLAR ENVELOPES",
    original,
    annual_cf,
    root / "processed_solar_weo_siting"
         / "siting-envelope-weights-2025.npz",
    91,
)

# ------------------------------------------------------------
# 6. Additional 98 envelopes.
# ------------------------------------------------------------

fine_reference = (
    root / "processed_fine_solar_weo"
    / "siting-envelope-weights-2025.npz"
)

fine_pass = audit_weights(
    "FINE SOLAR ENVELOPES: FULL-PRECISION ANNUAL CF",
    fine,
    annual_cf,
    fine_reference,
    98,
)

# The fine builder can reuse an exported annual CF table.
# If full-precision reconstruction differs, test that path.

if not fine_pass:

    print("\nTesting historical CSV precision path.")

    fine_pass = audit_weights(
        "FINE SOLAR ENVELOPES: HISTORICAL CSV ANNUAL CF",
        fine,
        historical_cf,
        fine_reference,
        98,
    )

# ------------------------------------------------------------
# 7. Final result.
# ------------------------------------------------------------

passed = annual_pass and original_pass and fine_pass

print("\n" + "=" * 72)
print("FINAL SOLAR ENVELOPE AUDIT")
print("=" * 72)

print("Annual cell CF:",
      "PASS" if annual_pass else "FAIL")

print("Original envelope weights:",
      "PASS" if original_pass else "FAIL")

print("Fine envelope weights:",
      "PASS" if fine_pass else "FAIL")

print("OVERALL RESULT:", "PASS" if passed else "FAIL")
print("No scientific datasets written or modified.")
print("No raw NetCDF files accessed.")
print("No hourly profiles regenerated.")

raise SystemExit(0 if passed else 1)
