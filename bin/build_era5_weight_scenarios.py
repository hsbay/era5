#!/usr/bin/env python3

from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "config" / "era5-region-weights.csv"

OUT_2025 = (
    ROOT / "config" / "era5-region-weights-2025.csv"
)

OUT_DIVERSIFIED = (
    ROOT / "config" / "era5-region-weights-2038-diversified.csv"
)

OUT_CONCENTRATED = (
    ROOT / "config" / "era5-region-weights-2038-concentrated.csv"
)


# ============================================================
# 2038 DIVERSIFIED SOLAR SCENARIO
#
# These are scenario assumptions, NOT a forecast.
#
# Solar fleet remains Asia-heavy, but is substantially more
# geographically distributed than the 2025 installed fleet.
#
# Wind geography is deliberately NOT changed by this script.
# ============================================================

DIVERSIFIED_SOLAR = {
    "EastAsia":       0.35,
    "India":          0.10,
    "SEAsia":         0.06,

    "Europe_west":    0.08,
    "Europe_east":    0.04,

    "NA_west":        0.07,
    "NA_central":     0.05,
    "NA_east":        0.04,

    "SA_north":       0.04,
    "SA_south":       0.03,

    "Africa_north":   0.04,
    "Africa_south":   0.03,

    "MiddleEast":     0.04,
    "Australia":      0.03,
}


# ============================================================
# CONCENTRATED SCENARIO
#
# 75% of 2025 installed-fleet geography
# 25% of the diversified 2038 case.
#
# This represents substantial persistence of today's geographic
# concentration while allowing some redistribution by 2038.
# ============================================================

CONCENTRATED_2025_SHARE = 0.75
CONCENTRATED_DIVERSIFIED_SHARE = 0.25


def validate_weights(df, label):
    required = {
        "region",
        "solar_weight",
        "wind_weight",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{label}: missing columns: {sorted(missing)}"
        )

    if df["region"].duplicated().any():
        dupes = (
            df.loc[
                df["region"].duplicated(),
                "region"
            ]
            .tolist()
        )

        raise RuntimeError(
            f"{label}: duplicate regions: {dupes}"
        )

    if df[
        ["solar_weight", "wind_weight"]
    ].isna().any().any():

        raise RuntimeError(
            f"{label}: blank weights found"
        )

    for col in ["solar_weight", "wind_weight"]:

        if (df[col] < 0).any():
            raise RuntimeError(
                f"{label}: negative value in {col}"
            )

        total = float(df[col].sum())

        if not np.isclose(total, 1.0, atol=1e-10):
            raise RuntimeError(
                f"{label}: {col} sums to "
                f"{total:.12f}, expected 1.0"
            )


def write_weights(df, path, label):
    validate_weights(df, label)

    df.to_csv(
        path,
        index=False,
        float_format="%.12f",
    )

    print(f"Wrote {label}:")
    print(f"  {path}")

    print(
        f"  solar sum: "
        f"{df['solar_weight'].sum():.12f}"
    )

    print(
        f"  wind sum:  "
        f"{df['wind_weight'].sum():.12f}"
    )

    print()


def main():

    if not SOURCE.exists():
        raise RuntimeError(
            f"Source weights file not found: {SOURCE}"
        )

    base = pd.read_csv(SOURCE)

    validate_weights(
        base,
        "current 2025 weights",
    )

    base_regions = set(base["region"])

    scenario_regions = set(DIVERSIFIED_SOLAR)

    if base_regions != scenario_regions:

        missing_from_scenario = (
            base_regions - scenario_regions
        )

        extra_in_scenario = (
            scenario_regions - base_regions
        )

        raise RuntimeError(
            "Region mismatch.\n"
            f"Missing from diversified scenario: "
            f"{sorted(missing_from_scenario)}\n"
            f"Extra in diversified scenario: "
            f"{sorted(extra_in_scenario)}"
        )


    # --------------------------------------------------------
    # 1. Exact 2025 baseline
    # --------------------------------------------------------

    weights_2025 = base.copy()


    # --------------------------------------------------------
    # 2. 2038 diversified solar
    #
    # Preserve wind exactly as 2025.
    # --------------------------------------------------------

    weights_div = base.copy()

    weights_div["solar_weight"] = (
        weights_div["region"]
        .map(DIVERSIFIED_SOLAR)
        .astype(float)
    )


    # --------------------------------------------------------
    # 3. 2038 concentrated solar
    #
    # Blend 2025 solar geography with diversified case.
    # Preserve wind exactly as 2025.
    # --------------------------------------------------------

    weights_con = base.copy()

    diversified_lookup = (
        weights_div
        .set_index("region")["solar_weight"]
    )

    weights_con["solar_weight"] = [
        (
            CONCENTRATED_2025_SHARE
            * row.solar_weight
        )
        +
        (
            CONCENTRATED_DIVERSIFIED_SHARE
            * diversified_lookup.loc[row.region]
        )
        for row in base.itertuples()
    ]


    # --------------------------------------------------------
    # Write files
    # --------------------------------------------------------

    write_weights(
        weights_2025,
        OUT_2025,
        "2025 baseline",
    )

    write_weights(
        weights_div,
        OUT_DIVERSIFIED,
        "2038 diversified solar",
    )

    write_weights(
        weights_con,
        OUT_CONCENTRATED,
        "2038 concentrated solar",
    )


    # --------------------------------------------------------
    # Comparison table
    # --------------------------------------------------------

    comparison = pd.DataFrame({
        "region": base["region"],

        "solar_2025": (
            weights_2025["solar_weight"]
        ),

        "solar_2038_concentrated": (
            weights_con["solar_weight"]
        ),

        "solar_2038_diversified": (
            weights_div["solar_weight"]
        ),

        "wind_2025_all_scenarios": (
            base["wind_weight"]
        ),
    })

    print("=" * 78)
    print("SOLAR GEOGRAPHY SCENARIO COMPARISON")
    print("=" * 78)

    print(
        comparison
        .sort_values(
            "solar_2025",
            ascending=False,
        )
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()
    print(
        "NOTE: 2038 solar weights are scenario assumptions, "
        "not forecasts."
    )

    print(
        "NOTE: Wind weights are unchanged from the 2025 "
        "capacity-informed baseline in all three scenarios."
    )


if __name__ == "__main__":
    main()
