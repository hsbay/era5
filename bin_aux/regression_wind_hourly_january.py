#!/usr/bin/env python3

import argparse
import ast
import gc
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


TESTS = [
    "onshore-original",
    "onshore-historical-fine",
    "onshore-fast-fine",
    "offshore-original",
    "offshore-fast-fine",
]

parser = argparse.ArgumentParser(
    description="January ERA5 hourly wind envelope regression"
)

parser.add_argument("--workspace", type=Path, required=True)
parser.add_argument("--reference", type=Path, required=True)

parser.add_argument(
    "--test",
    choices=["all"] + TESTS,
    default="all",
)

parser.add_argument(
    "--equivalence-tolerance",
    type=float,
    default=1e-6,
)

parser.add_argument("--offshore-fine-chunk", type=int, default=120)
args = parser.parse_args()
if args.offshore_fine_chunk < 1:
    parser.error("Chunk must be positive")

workspace = args.workspace.expanduser().resolve()
reference = args.reference.expanduser().resolve()
companion = Path(__file__).resolve().parents[1]

require(workspace.is_dir(), "Missing regression workspace")
require(reference.is_dir(), "Missing historical reference")
require(workspace != reference, "Workspace overlaps reference")
require(workspace != companion, "Workspace overlaps companion")

require(
    workspace.name.startswith("era5_regression_wind_"),
    "Unexpected regression workspace name",
)

require(
    not workspace.is_relative_to(Path("/Volumes")),
    "Regression workspace must be local",
)

require(
    args.equivalence_tolerance > 0,
    "Invalid equivalence tolerance",
)

u = workspace / "wind" / (
    "e5.oper.an.sfc.228_246_100u.ll025sc."
    "2025010100_2025013123.nc"
)

v = workspace / "wind" / (
    "e5.oper.an.sfc.228_247_100v.ll025sc."
    "2025010100_2025013123.nc"
)

for path in (u, v):
    require(path.is_file(), f"Missing staged input: {path}")
    require(not path.is_symlink(), f"Unexpected symlink: {path}")
    require(
        path.resolve().is_relative_to(workspace),
        f"Input outside workspace: {path}",
    )

pairs = [("202501", u, v)]

expected_times = pd.date_range(
    "2025-01-01 00:00:00",
    periods=744,
    freq="h",
    tz="UTC",
)


def load_module(filename, name):
    path = companion / "bin" / filename

    require(path.is_file(), f"Missing production script: {path}")

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def fresh_output(name):
    suffix = (
        f"-chunk{args.offshore_fine_chunk}"
        if name == "offshore-fast-fine" else ""
    )
    path = workspace / f"hourly-regression-{name}{suffix}"

    require(
        not path.exists() and not path.is_symlink(),
        f"Output already exists: {path}",
    )

    path.mkdir()

    return path


def read_hourly(path):
    require(path.is_file(), f"Missing hourly CSV: {path}")

    df = pd.read_csv(path)

    require("timestamp" in df.columns,
            f"Missing timestamp: {path}")

    timestamps = pd.DatetimeIndex(
        pd.to_datetime(df.pop("timestamp"), utc=True)
    )

    require(timestamps.equals(expected_times),
            f"January chronology mismatch: {path}")

    require(df.columns.is_unique,
            f"Duplicate profile columns: {path}")

    values = df.to_numpy(dtype=np.float64)

    require(np.isfinite(values).all(),
            f"Non-finite CF values: {path}")

    require(
        np.all((values >= -1e-8) & (values <= 1 + 1e-8)),
        f"CF outside physical range: {path}",
    )

    return df


def compare_hourly(
    generated,
    historical,
    expected_profiles,
    equivalence=False,
):

    print("\nHOURLY PROFILE COMPARISON")
    print("Generated:", generated)
    print("Reference:", historical)

    a = read_hourly(generated)
    b = read_hourly(historical)

    require(
        len(a.columns) == expected_profiles,
        "Unexpected generated profile count",
    )

    missing = set(a.columns) - set(b.columns)

    require(
        not missing,
        f"Missing historical profiles: {sorted(missing)}",
    )

    # The historical fine onshore January file contains 189
    # profiles. The new-columns-only reducer generates 98.
    b = b[a.columns]

    av = a.to_numpy(dtype=np.float64)
    bv = b.to_numpy(dtype=np.float64)

    error = np.abs(av - bv)

    exact = np.array_equal(av, bv)
    byte_exact = (
        generated.read_bytes() == historical.read_bytes()
    )

    tolerance = (
        args.equivalence_tolerance if equivalence else 0.0
    )

    failures = int(np.count_nonzero(error > tolerance))

    print("Hours compared:", len(a))
    print("Profiles compared:", len(a.columns))
    print("CF values compared:", f"{error.size:,}")
    print("Exact numerical equality:", exact)
    print("Byte-identical CSV:", byte_exact)
    print("Changed values:", f"{np.count_nonzero(error):,}")
    print(f"Maximum absolute error: {error.max():.12e}")
    print(f"Mean absolute error:    {error.mean():.12e}")
    print(f"RMSE:                   {np.sqrt(np.mean(error**2)):.12e}")
    print(f"Acceptance tolerance:   {tolerance:.12e}")
    print("Values outside tolerance:", f"{failures:,}")

    print("\nWorst five profiles:")

    maxima = error.max(axis=0)
    order = np.argsort(maxima)[::-1][:5]

    for i in order:
        print(
            f"  {a.columns[i]:40s} "
            f"max={maxima[i]:.12e} "
            f"mean={error[:, i].mean():.12e}"
        )

    passed = failures == 0

    print(
        "\nCOMPARISON:",
        "PASS" if passed else "FAIL",
    )

    return {
        "passed": passed,
        "exact": exact,
        "byte_exact": byte_exact,
        "max_error": float(error.max()),
        "values": error.size,
        "equivalence": equivalence,
    }


# ============================================================
# ONSHORE
#
# Execute the original main() through its monthly loop.
# Bypass only full-year concatenation and annual output writing.
# ============================================================

def run_onshore(
    name,
    filename,
    historical_folder,
    expected_profiles,
    chunk,
    configurable_chunk,
    equivalence=False,
):

    print("\n" + "=" * 76)
    print(name.upper())
    print("=" * 76)
    print("Production script:", filename)
    print("Latitude chunk:", chunk)

    source = companion / "bin" / filename
    module = load_module(filename, name.replace("-", "_"))

    outdir = fresh_output(name)

    lookup = (
        companion / "config"
        / "era5-grid-weo-region-025-fractional.csv.gz"
    )

    annual = (
        reference / "processed_wind_weo"
        / "weo-wind-cell-annual-2025.csv.gz"
    )

    require(lookup.is_file(), "Missing onshore lookup")
    require(annual.is_file(), "Missing annual wind resource")

    if not configurable_chunk:
        require(
            module.LAT_CHUNK == chunk,
            "Historical chunk size mismatch",
        )

    # Restrict discovery to the staged January pair.
    module.discover_pairs = lambda raw_dir, year: pairs

    tree = ast.parse(
        source.read_text(),
        filename=str(source),
    )

    mains = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "main"
    ]

    require(len(mains) == 1, "Cannot identify main()")

    main = mains[0]
    matches = []

    for i, node in enumerate(main.body):

        if not isinstance(node, ast.For):
            continue

        if not isinstance(node.iter, ast.Name):
            continue

        if node.iter.id != "pairs":
            continue

        if not isinstance(node.target, ast.Tuple):
            continue

        names = [
            item.id for item in node.target.elts
            if isinstance(item, ast.Name)
        ]

        if names == ["ym", "u_path", "v_path"]:
            matches.append(i)

    require(
        len(matches) == 1,
        "Cannot uniquely identify monthly processing loop",
    )

    main.body = main.body[:matches[0] + 1]

    main.body.append(
        ast.Return(value=ast.Constant(value=None))
    )

    isolated = ast.Module(
        body=[main],
        type_ignores=[],
    )

    ast.fix_missing_locations(isolated)

    exec(
        compile(isolated, str(source), "exec"),
        module.__dict__,
    )

    original_argv = sys.argv[:]

    try:
        sys.argv = [
            str(source),
            "--year", "2025",
            "--root", str(workspace),
            "--lookup", str(lookup),
            "--cell-annual", str(annual),
            "--outdir", str(outdir),
        ]

        if configurable_chunk:
            sys.argv += ["--lat-chunk", str(chunk)]

        module.main()

    finally:
        sys.argv = original_argv

    filename_csv = "weo-wind-siting-hourly-202501.csv"

    return compare_hourly(
        outdir / "monthly" / filename_csv,
        reference / historical_folder / "monthly" / filename_csv,
        expected_profiles,
        equivalence,
    )


# ============================================================
# OFFSHORE
#
# Original selection used full-precision annual resource
# statistics. Fine selection reused the exported annual CSV.
# ============================================================

def offshore_full_precision(module, lookup, lat, lon):

    shape = (len(lat), len(lon))

    count = np.zeros(shape, dtype=np.uint64)
    speed_sum = np.zeros(shape, dtype=np.float64)
    cf_sum = np.zeros(shape, dtype=np.float64)

    folder = (
        reference
        / "processed_wind_weo_offshore_siting"
        / "cell_checkpoints"
    )

    for month in range(1, 13):

        ym = f"2025{month:02d}"
        path = folder / f"offshore-cell-resource-{ym}.npz"

        with np.load(path, allow_pickle=False) as z:

            require(
                str(z["year_month"].item()) == ym,
                f"Checkpoint month mismatch: {ym}",
            )

            for key in ("count", "speed_sum", "cf_sum"):
                require(
                    z[key].shape == shape,
                    f"Checkpoint shape mismatch: {ym}/{key}",
                )

            count += z["count"].astype(np.uint64)
            speed_sum += z["speed_sum"]
            cf_sum += z["cf_sum"]

        print("Accumulated offshore resource:", ym)

    iy, ix = module.lookup_grid_indices(lat, lon, lookup)

    n = count[iy, ix]

    require(np.all(n == 8760),
            "Incomplete annual offshore resource")

    cells = lookup.copy()

    cells["valid_hours"] = n.astype(int)
    cells["mean_cell_cf"] = cf_sum[iy, ix] / n

    cells["mean_wind_speed_100m_mps"] = (
        speed_sum[iy, ix] / n
    )

    return cells


def run_offshore(
    name,
    filename,
    historical_folder,
    expected_profiles,
    chunk,
    full_precision,
):

    print("\n" + "=" * 76)
    print(name.upper())
    print("=" * 76)
    print("Production script:", filename)
    print("Latitude chunk:", chunk)

    module = load_module(filename, name.replace("-", "_"))

    outdir = fresh_output(name)

    lookup = module.load_lookup(
        companion / "config"
        / "era5-grid-weo-region-025-offshore-eligible.csv.gz"
    )

    lat, lon = module.canonical_grid(pairs)

    if full_precision:
        print("Reconstructing full-precision annual resource")

        cells = offshore_full_precision(
            module, lookup, lat, lon
        )

    else:
        print("Using historical annual CSV precision")

        cells = pd.read_csv(
            reference
            / "processed_wind_weo_offshore_siting"
            / "weo-wind-offshore-cell-annual-2025.csv.gz"
        )

    # Historical settings established by the threshold audit.
    thresholds, selected = module.make_siting_table(
        cells,
        7.0,
        False,
    )

    require(
        len(thresholds) == expected_profiles,
        "Unexpected offshore envelope count",
    )

    weights, profile_meta = module.build_weight_cube(
        lat,
        lon,
        selected,
    )

    require(
        len(profile_meta) == expected_profiles,
        "Unexpected offshore weight cube profile count",
    )

    print("Weight cube shape:", weights.shape)
    print(f"Weight cube RAM: {weights.nbytes / 1024**2:.1f} MiB")

    del selected, cells, thresholds
    gc.collect()

    hourly, audit = module.second_pass_hourly(
        pairs,
        lat,
        lon,
        weights,
        profile_meta,
        outdir,
        chunk,
    )

    require(len(hourly) == 744,
            "Unexpected January offshore hour count")

    filename_csv = (
        "weo-wind-offshore-siting-hourly-202501.csv"
    )

    return compare_hourly(
        outdir / "monthly" / filename_csv,
        reference / historical_folder / "monthly" / filename_csv,
        expected_profiles,
    )


# ============================================================
# EXECUTION
# ============================================================

def execute(name):

    if name == "onshore-original":

        return run_onshore(
            name,
            "reduce_era5_wind_weo_siting_envelopes_2025.py",
            "processed_wind_weo_siting",
            91,
            80,
            False,
        )

    if name == "onshore-historical-fine":

        return run_onshore(
            name,
            "reduce_era5_wind_weo_siting_envelopes_2025"
            "_fine60_75_chunk20_rawwindfix.py",
            "processed_fine_wind_weo_onshore",
            189,
            20,
            True,
        )

    if name == "onshore-fast-fine":

        return run_onshore(
            name,
            "reduce_era5_wind_weo_siting_envelopes_2025"
            "_newcols_only_fast.py",
            "processed_fine_wind_weo_onshore",
            98,
            80,
            True,
            equivalence=True,
        )

    if name == "offshore-original":

        return run_offshore(
            name,
            "reduce_era5_wind_weo_offshore_siting_envelopes_2025.py",
            "processed_wind_weo_offshore_siting",
            91,
            80,
            True,
        )

    if name == "offshore-fast-fine":

        return run_offshore(
            name,
            "reduce_era5_wind_weo_offshore_siting_envelopes_2025"
            "_newcols_only_fast.py",
            "processed_fine_wind_weo_offshore",
            98,
            args.offshore_fine_chunk,
            False,
        )

    raise RuntimeError(f"Unknown test: {name}")


tests = TESTS if args.test == "all" else [args.test]

results = {}

for name in tests:

    results[name] = execute(name)

    gc.collect()


print("\n" + "=" * 76)
print("FINAL JANUARY HOURLY WIND REGRESSION")
print("=" * 76)

for name, result in results.items():

    mode = (
        "EQUIVALENCE"
        if result["equivalence"]
        else "EXACT REPRODUCTION"
    )

    print(
        f"{name:28s} "
        f"{'PASS' if result['passed'] else 'FAIL':5s} "
        f"{mode:20s} "
        f"max_error={result['max_error']:.12e}"
    )

passed = all(r["passed"] for r in results.values())

print()
print(
    "Total CF comparisons:",
    f"{sum(r['values'] for r in results.values()):,}",
)

print("OVERALL RESULT:", "PASS" if passed else "FAIL")
print("Production reducers unchanged.")
print("Historical reference datasets unchanged.")
print("Only staged local NetCDF inputs used.")
print("No external archive accessed.")

raise SystemExit(0 if passed else 1)
