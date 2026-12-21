#!/usr/bin/env python3

import argparse
import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


parser = argparse.ArgumentParser(
    description="Isolated January ERA5 raw wind regression"
)

parser.add_argument("--workspace", type=Path, required=True)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument(
    "--technology",
    choices=["onshore", "offshore", "both"],
    default="both",
)

args = parser.parse_args()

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

raw = workspace / "wind"

u = raw / (
    "e5.oper.an.sfc.228_246_100u.ll025sc."
    "2025010100_2025013123.nc"
)

v = raw / (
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


def load_module(filename, name):
    path = companion / "bin" / filename

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def fresh_output(name):
    path = workspace / name

    require(
        not path.exists() and not path.is_symlink(),
        f"Output already exists: {path}",
    )

    path.mkdir()

    return path


def compare_npz(generated, historical):

    print("\nCHECKPOINT COMPARISON")
    print("Generated:", generated)
    print("Reference:", historical)

    passed = True

    with np.load(generated, allow_pickle=False) as a:
        with np.load(historical, allow_pickle=False) as b:

            require(
                set(a.files) == set(b.files),
                "Checkpoint schema mismatch",
            )

            for key in b.files:

                av = a[key]
                bv = b[key]

                same_shape = av.shape == bv.shape
                same_dtype = av.dtype == bv.dtype

                require(same_shape, f"{key}: shape mismatch")
                require(same_dtype, f"{key}: dtype mismatch")

                if np.issubdtype(av.dtype, np.floating):
                    exact = np.array_equal(
                        av, bv, equal_nan=True
                    )
                else:
                    exact = np.array_equal(av, bv)

                print(
                    f"{key:20s} "
                    f"shape={str(av.shape):18s} "
                    f"dtype={str(av.dtype):10s} "
                    f"{'EXACT' if exact else 'DIFFERENT'}"
                )

                if not exact and np.issubdtype(
                    av.dtype, np.number
                ):
                    finite = np.isfinite(av) & np.isfinite(bv)

                    if finite.any():
                        error = np.abs(
                            av[finite].astype(np.float64)
                            - bv[finite].astype(np.float64)
                        )

                        print(
                            f"  Maximum finite error: "
                            f"{error.max():.12e}"
                        )

                passed = passed and exact

    print("CHECKPOINT:", "PASS" if passed else "FAIL")

    return passed


# ============================================================
# Onshore: execute original main() through its monthly loop.
# ============================================================

def run_onshore():

    print("\n" + "=" * 72)
    print("JANUARY ONSHORE RAW WIND REGRESSION")
    print("=" * 72)

    filename = (
        "reduce_era5_wind_weo_2025_fractional_checkpointed.py"
    )

    source = companion / "bin" / filename

    module = load_module(filename, "onshore_regression")

    require(module.LAT_CHUNK == 80,
            "Unexpected historical chunk size")

    outdir = fresh_output("processed_wind_weo")

    lookup = (
        companion / "config"
        / "era5-grid-weo-region-025-fractional.csv.gz"
    )

    # Restrict discovery to the verified local January pair.
    module.discover_pairs = lambda raw_dir, year: pairs

    # Extract main() without changing its scientific operations.
    tree = ast.parse(source.read_text(), filename=str(source))

    mains = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "main"
    ]

    require(len(mains) == 1, "Cannot identify original main()")

    main = mains[0]

    # Locate the original monthly processing loop.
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

    # Stop before annual aggregation and completeness checks.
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
            "--outdir", str(outdir),
        ]

        module.main()

    finally:
        sys.argv = original_argv

    generated = outdir / "monthly"
    historical = reference / "processed_wind_weo/monthly"

    npz_pass = compare_npz(
        generated / "weo-wind-cell-accum-202501.npz",
        historical / "weo-wind-cell-accum-202501.npz",
    )

    name = "weo-wind-hourly-202501.csv"

    csv_pass = (
        (generated / name).read_bytes()
        == (historical / name).read_bytes()
    )

    print(
        "\nRegional hourly CSV:",
        "BYTE-IDENTICAL" if csv_pass else "DIFFERENT",
    )

    return npz_pass and csv_pass


# ============================================================
# Offshore: call the original first-pass function directly.
# ============================================================

def run_offshore():

    print("\n" + "=" * 72)
    print("JANUARY OFFSHORE RAW WIND REGRESSION")
    print("=" * 72)

    module = load_module(
        "reduce_era5_wind_weo_offshore_siting_envelopes_2025.py",
        "offshore_regression",
    )

    require(module.LAT_CHUNK == 80,
            "Unexpected historical chunk size")

    outdir = fresh_output(
        "processed_wind_weo_offshore_siting"
    )

    lookup = module.load_lookup(
        companion / "config"
        / "era5-grid-weo-region-025-offshore-eligible.csv.gz"
    )

    lat, lon = module.canonical_grid(pairs)

    cells = module.first_pass_cell_resource(
        pairs,
        lat,
        lon,
        lookup,
        outdir,
        80,
    )

    require(
        np.all(cells["valid_hours"].to_numpy() == 744),
        "Incomplete January offshore coverage",
    )

    name = "offshore-cell-resource-202501.npz"

    return compare_npz(
        outdir / "cell_checkpoints" / name,
        reference
        / "processed_wind_weo_offshore_siting"
        / "cell_checkpoints"
        / name,
    )


results = {}

if args.technology in ("onshore", "both"):
    results["Onshore"] = run_onshore()

if args.technology in ("offshore", "both"):
    results["Offshore"] = run_offshore()

print("\n" + "=" * 72)
print("JANUARY RAW WIND REGRESSION RESULTS")
print("=" * 72)

for name, passed in results.items():
    print(f"{name:20s} {'PASS' if passed else 'FAIL'}")

passed = all(results.values())

print("OVERALL RESULT:", "PASS" if passed else "FAIL")
print("Production reducers unchanged.")
print("Historical reference files unchanged.")
print("Only staged local NetCDF inputs used.")
print("No external archive accessed.")

raise SystemExit(0 if passed else 1)
