#!/usr/bin/env python3

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


parser = argparse.ArgumentParser(
    description="Read-only wind envelope selection regression"
)

parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--tpss-root", type=Path, required=True)

args = parser.parse_args()

root = args.root.expanduser().resolve()
tpss = args.tpss_root.expanduser().resolve()
companion = Path(__file__).resolve().parents[1]


def load_builder(filename, name):
    path = companion / "bin" / filename
    require(path.is_file(), f"Missing builder: {path}")

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def compare_tables(
    label,
    calculated,
    historical,
    keys,
    decimals,
):

    print(f"\n{label}")
    print("Reconstructed rows:", f"{len(calculated):,}")
    print("Historical rows:   ", f"{len(historical):,}")

    require(
        set(calculated.columns) == set(historical.columns),
        f"{label}: column schema mismatch",
    )

    require(
        not calculated.duplicated(keys).any(),
        f"{label}: duplicate reconstructed keys",
    )

    require(
        not historical.duplicated(keys).any(),
        f"{label}: duplicate historical keys",
    )

    a = calculated.set_index(keys).sort_index()
    b = historical.set_index(keys).sort_index()

    missing = b.index.difference(a.index)
    extra = a.index.difference(b.index)

    print("Missing keys:", f"{len(missing):,}")
    print("Extra keys:  ", f"{len(extra):,}")

    if len(missing) or len(extra):
        print("Example missing keys:", list(missing[:5]))
        print("Example extra keys:  ", list(extra[:5]))
        print("TABLE COMPARISON: FAIL")
        return False

    tolerance = 0.51 * 10.0 ** (-decimals)

    passed = True

    for col in b.columns:

        av = a[col].to_numpy()
        bv = b[col].to_numpy()

        if pd.api.types.is_numeric_dtype(b[col]):

            require(
                np.isfinite(av).all()
                and np.isfinite(bv).all(),
                f"{label}: non-finite values in {col}",
            )

            error = np.abs(
                av.astype(np.float64)
                - bv.astype(np.float64)
            )

            if pd.api.types.is_integer_dtype(b[col]):
                tol = 0.0
            else:
                tol = tolerance

            failures = int(np.count_nonzero(error > tol))
            maximum = float(error.max()) if error.size else 0.0

            ok = failures == 0

            print(
                f"  {col:44s} "
                f"max_error={maximum:.6e} "
                f"outside={failures:,} "
                f"{'PASS' if ok else 'FAIL'}"
            )

        else:

            failures = int(np.count_nonzero(av != bv))
            ok = failures == 0

            print(
                f"  {col:44s} "
                f"mismatches={failures:,} "
                f"{'PASS' if ok else 'FAIL'}"
            )

        passed = passed and ok

    print("TABLE COMPARISON:", "PASS" if passed else "FAIL")

    return passed


def audit_area_closure(thresholds):

    target = (
        thresholds["total_weighted_area"].to_numpy()
        * thresholds["siting_pct"].to_numpy()
        / 100.0
    )

    actual = thresholds["selected_weighted_area"].to_numpy()

    error = np.abs(actual - target)
    relative = error / target

    print("\nSelected-area closure:")
    print(f"  Maximum absolute error: {error.max():.12e}")
    print(f"  Maximum relative error: {relative.max():.12e}")

    passed = bool(np.all(
        error <= np.maximum(
            1e-7,
            thresholds["total_weighted_area"].to_numpy() * 1e-10,
        )
    ))

    print("AREA CLOSURE:", "PASS" if passed else "FAIL")

    return passed


# ============================================================
# Onshore envelope selection
# ============================================================

def audit_onshore(label, filename, threshold_path, expected):

    print("\n" + "=" * 76)
    print(label)
    print("=" * 76)

    builder = load_builder(filename, label.replace(" ", "_"))

    lookup = builder.load_lookup(
        companion / "config"
        / "era5-grid-weo-region-025-fractional.csv.gz"
    )

    cells = builder.load_cell_annual(
        root / "processed_wind_weo"
        / "weo-wind-cell-annual-2025.csv.gz"
    )

    print("Annual resource cells:", f"{len(cells):,}")
    print("Fractional lookup rows:", f"{len(lookup):,}")

    thresholds, selected = builder.make_siting_table(
        lookup,
        cells,
    )

    require(
        len(thresholds) == expected,
        "Unexpected onshore envelope count",
    )

    historical = pd.read_csv(threshold_path)

    print("Selected lookup rows:", f"{len(selected):,}")

    result = compare_tables(
        "Onshore threshold comparison",
        thresholds,
        historical,
        keys=["weo_region", "siting_pct"],
        decimals=10,
    )

    area_pass = audit_area_closure(thresholds)

    del selected

    return result and area_pass


original_onshore = audit_onshore(
    "ORIGINAL ONSHORE ENVELOPES",
    "reduce_era5_wind_weo_siting_envelopes_2025.py",
    tpss / "IN/era5_resource/wind-siting-thresholds-2025.csv",
    91,
)

fine_onshore = audit_onshore(
    "FINE ONSHORE ENVELOPES",
    "reduce_era5_wind_weo_siting_envelopes_2025_newcols_only_fast.py",
    root / "processed_fine_wind_weo_onshore"
         / "siting-thresholds-2025.csv",
    98,
)


# ============================================================
# Reconstruct full-precision offshore annual statistics.
# ============================================================

print("\n" + "=" * 76)
print("RECONSTRUCTING FULL-PRECISION OFFSHORE RESOURCE")
print("=" * 76)

offshore_root = root / "processed_wind_weo_offshore_siting"

offshore_original_builder = load_builder(
    "reduce_era5_wind_weo_offshore_siting_envelopes_2025.py",
    "offshore_original",
)

offshore_fine_builder = load_builder(
    "reduce_era5_wind_weo_offshore_siting_envelopes_2025_newcols_only_fast.py",
    "offshore_fine",
)

lookup = offshore_original_builder.load_lookup(
    companion / "config"
    / "era5-grid-weo-region-025-offshore-eligible.csv.gz"
)

csv_cells = pd.read_csv(
    offshore_root / "weo-wind-offshore-cell-annual-2025.csv.gz"
)

shape = (721, 1440)

count = np.zeros(shape, dtype=np.uint64)
speed_sum = np.zeros(shape, dtype=np.float64)
cf_sum = np.zeros(shape, dtype=np.float64)

for month in range(1, 13):

    ym = f"2025{month:02d}"

    path = (
        offshore_root / "cell_checkpoints"
        / f"offshore-cell-resource-{ym}.npz"
    )

    with np.load(path, allow_pickle=False) as z:

        require(
            str(z["year_month"].item()) == ym,
            f"Checkpoint month mismatch: {ym}",
        )

        count += z["count"].astype(np.uint64)
        speed_sum += z["speed_sum"]
        cf_sum += z["cf_sum"]

    print(f"Accumulated offshore checkpoint: {ym}")


# Align the original geographic lookup with the historical
# annual resource table, retaining lookup precision.

cell_keys = ["latitude", "longitude", "weo_region"]

full_cells = lookup.copy()

require(
    not full_cells.duplicated(cell_keys).any(),
    "Duplicate offshore lookup keys",
)

require(
    not csv_cells.duplicated(cell_keys).any(),
    "Duplicate annual offshore resource keys",
)

historical_keys = csv_cells[cell_keys].copy()

full_cells = historical_keys.merge(
    full_cells,
    on=cell_keys,
    how="left",
    validate="one_to_one",
)

require(
    full_cells["eligible_area_weight"].notna().all(),
    "Historical offshore cells missing from lookup",
)

lat = full_cells["latitude"].to_numpy(dtype=np.float64)
lon = full_cells["longitude"].to_numpy(dtype=np.float64)

y = np.rint((90.0 - lat) * 4).astype(np.int64)
x = np.rint(np.mod(lon, 360.0) * 4).astype(np.int64) % 1440

require(np.all((y >= 0) & (y < 721)),
        "Invalid offshore latitude indices")

n = count[y, x]

require(np.all(n == 8760),
        "Incomplete offshore annual coverage")

full_cells["valid_hours"] = n
full_cells["mean_cell_cf"] = cf_sum[y, x] / n
full_cells["mean_wind_speed_100m_mps"] = speed_sum[y, x] / n

print("Full-precision resource rows:", f"{len(full_cells):,}")

for col in ["mean_cell_cf", "mean_wind_speed_100m_mps"]:

    error = np.abs(
        full_cells[col].to_numpy()
        - csv_cells[col].to_numpy()
    )

    print(f"{col}: maximum CSV difference={error.max():.12e}")

    require(
        error.max() <= 1e-8,
        f"Annual offshore resource mismatch: {col}",
    )


# ============================================================
# Offshore envelope selection
# ============================================================

def audit_offshore(
    label,
    builder,
    cells,
    folder,
    expected,
):

    print("\n" + "=" * 76)
    print(label)
    print("=" * 76)

    historical_thresholds = pd.read_csv(
        folder / "offshore-wind-siting-thresholds-2025.csv"
    )

    historical_selected = pd.read_csv(
        folder / "offshore-wind-selected-envelope-cells-2025.csv.gz"
    )

    speed_thresholds = historical_thresholds[
        "global_min_mean_wind_speed_100m_mps"
    ].unique()

    require(
        len(speed_thresholds) == 1,
        "Inconsistent historical wind-speed threshold",
    )

    min_speed = float(speed_thresholds[0])

    classes = set(historical_thresholds["profile_class"])

    include_foundations = bool(
        classes.intersection({"fixed", "floating"})
    )

    print("Minimum mean wind speed:", min_speed, "m/s")
    print("Historical profile classes:", sorted(classes))
    print("Foundation-specific profiles:", include_foundations)

    thresholds, selected = builder.make_siting_table(
        cells,
        min_speed,
        include_foundations,
    )

    require(
        len(thresholds) == expected,
        "Unexpected offshore envelope count",
    )

    threshold_pass = compare_tables(
        "Offshore threshold comparison",
        thresholds,
        historical_thresholds,
        keys=["weo_region", "profile_class", "siting_pct"],
        decimals=10,
    )

    selected_pass = compare_tables(
        "Offshore selected-cell comparison",
        selected,
        historical_selected,
        keys=[
            "weo_region",
            "profile_class",
            "siting_pct",
            "latitude",
            "longitude",
        ],
        decimals=8,
    )

    area_pass = audit_area_closure(thresholds)

    return threshold_pass and selected_pass and area_pass


original_offshore = audit_offshore(
    "ORIGINAL OFFSHORE ENVELOPES: FULL PRECISION",
    offshore_original_builder,
    full_cells,
    offshore_root,
    91,
)

fine_offshore = audit_offshore(
    "FINE OFFSHORE ENVELOPES: HISTORICAL CSV PRECISION",
    offshore_fine_builder,
    csv_cells,
    root / "processed_fine_wind_weo_offshore",
    98,
)


# ============================================================
# Final results
# ============================================================

results = {
    "Original onshore": original_onshore,
    "Fine onshore": fine_onshore,
    "Original offshore": original_offshore,
    "Fine offshore": fine_offshore,
}

print("\n" + "=" * 76)
print("FINAL WIND ENVELOPE SELECTION AUDIT")
print("=" * 76)

for label, passed in results.items():
    print(f"{label:25s} {'PASS' if passed else 'FAIL'}")

passed = all(results.values())

print("\nOVERALL RESULT:", "PASS" if passed else "FAIL")
print("No scientific datasets written or modified.")
print("No raw NetCDF files accessed.")
print("No hourly profiles regenerated.")

raise SystemExit(0 if passed else 1)
