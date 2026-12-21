#!/usr/bin/env python3

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = ROOT / "processed" / "era5-cf-2025.csv"
DEFAULT_WEIGHTS = ROOT / "config" / "era5-region-weights.csv"
DEFAULT_OUTPUT = ROOT / "processed" / "TPSS-weather-2025.csv"

EXPECTED_HOURS = 8760

def load_weights(path):
    weights = pd.read_csv(path)

    required = {"region", "solar_weight", "wind_weight"}
    missing = required - set(weights.columns)
    if missing:
        raise RuntimeError(
            f"Weights file missing required columns: {sorted(missing)}"
        )

    if weights["region"].duplicated().any():
        dupes = weights.loc[weights["region"].duplicated(), "region"].tolist()
        raise RuntimeError(f"Duplicate regions in weights file: {dupes}")

    if weights[["solar_weight", "wind_weight"]].isna().any().any():
        raise RuntimeError(
            "Weights file contains blanks. Fill every solar_weight and "
            "wind_weight before running."
        )

    for col in ["solar_weight", "wind_weight"]:
        if (weights[col] < 0).any():
            raise RuntimeError(f"{col} contains negative values")

        total = float(weights[col].sum())
        if not np.isclose(total, 1.0, atol=1e-9):
            raise RuntimeError(
                f"{col} must sum to 1.0; got {total:.12f}"
            )

    return weights.set_index("region")


def validate_input(df):
    if "timestamp" not in df.columns:
        raise RuntimeError("Input is missing timestamp column")

    if len(df) != EXPECTED_HOURS:
        raise RuntimeError(
            f"Expected {EXPECTED_HOURS} rows; got {len(df)}"
        )

    if df["timestamp"].duplicated().any():
        raise RuntimeError("Duplicate timestamps found")

    if df.isna().any().any():
        raise RuntimeError(
            f"Input contains {int(df.isna().sum().sum())} missing cells"
        )

    expected = pd.date_range(
        "2025-01-01 00:00:00",
        "2026-01-01 00:00:00",
        inclusive="left",
        freq="h",
    )

    actual = pd.DatetimeIndex(df["timestamp"])
    if not actual.equals(expected):
        missing = len(expected.difference(actual))
        extra = len(actual.difference(expected))
        raise RuntimeError(
            f"Timestamp sequence mismatch: {missing} missing, {extra} extra"
        )


def normalize_shape(values, label):
    values = np.asarray(values, dtype=np.float64)

    if np.any(values < 0):
        raise RuntimeError(f"{label} contains negative availability")

    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError(f"{label} has invalid annual total: {total}")

    return values / total


def main():
    ap = argparse.ArgumentParser(
        description="Build global 2025 solar/wind hourly shapes for TPSS from precomputed regional capacity factors."
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    args = ap.parse_args()

    df = pd.read_csv(args.input, parse_dates=["timestamp"])
    validate_input(df)

    weights = load_weights(args.weights)
    regions = list(weights.index)

    for region in regions:
        solar_col = f"solar_cf_{region}"
        wind_col = f"wind_cf_{region}"

        if solar_col not in df.columns:
            raise RuntimeError(f"Missing ERA5 column: {solar_col}")
        if wind_col not in df.columns:
            raise RuntimeError(f"Missing ERA5 column: {wind_col}")

    global_solar_cf = np.zeros(len(df), dtype=np.float64)
    global_wind_cf = np.zeros(len(df), dtype=np.float64)

    diagnostics = []

    for region in regions:
        solar_cf = df[f"solar_cf_{region}"].to_numpy(dtype=np.float64)
        wind_cf = df[f"wind_cf_{region}"].to_numpy(dtype=np.float64)

        if np.any((solar_cf < 0) | (solar_cf > 1)):
            raise RuntimeError(f"solar_cf_{region} contains values outside 0..1")
        if np.any((wind_cf < 0) | (wind_cf > 1)):
            raise RuntimeError(f"wind_cf_{region} contains values outside 0..1")

        sw = float(weights.loc[region, "solar_weight"])
        ww = float(weights.loc[region, "wind_weight"])

        global_solar_cf += sw * solar_cf
        global_wind_cf += ww * wind_cf

        diagnostics.append({
            "region": region,
            "solar_weight": sw,
            "wind_weight": ww,
            "mean_solar_availability": float(solar_cf.mean()),
            "mean_wind_availability": float(wind_cf.mean()),
        })

    solar_shape = normalize_shape(global_solar_cf, "global solar")
    wind_shape = normalize_shape(global_wind_cf, "global wind")

    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "solar_shape": solar_shape,
        "wind_shape": wind_shape,
        "solar_global_cf_raw": global_solar_cf,
        "wind_global_cf_raw": global_wind_cf,
    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, float_format="%.10f")

    diag_path = args.output.with_name(
        args.output.stem + "-diagnostics.csv"
    )
    pd.DataFrame(diagnostics).to_csv(
        diag_path,
        index=False,
        float_format="%.8f",
    )

    print("\nValidation:")
    print(f"  rows:                 {len(out)}")
    print(f"  missing cells:        {int(out.isna().sum().sum())}")
    print(f"  solar shape sum:      {out['solar_shape'].sum():.12f}")
    print(f"  wind shape sum:       {out['wind_shape'].sum():.12f}")
    print(f"  mean global solar CF: {global_solar_cf.mean():.6f}")
    print(f"  mean global wind CF:  {global_wind_cf.mean():.6f}")

    print("\nWrote:")
    print(f"  {args.output}")
    print(f"  {diag_path}")


if __name__ == "__main__":
    main()
