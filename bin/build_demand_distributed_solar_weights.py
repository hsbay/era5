#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ERA5_ROOT = Path(__file__).resolve().parents[1]
WORKBENCH = ERA5_ROOT.parent
TPSS_ROOT = WORKBENCH / "TPSS"

BASE_WEIGHTS = (
    ERA5_ROOT / "config" / "era5-region-weights-2025.csv"
)

COUNTRY_MAPPING = (
    TPSS_ROOT
    / "config"
    / "load-shape-mapping-country-only-2025.csv"
)

OUTPUT = (
    ERA5_ROOT
    / "config"
    / "era5-region-weights-2038-demand-distributed.csv"
)


# Map existing TPSS load-shape IDs to ERA5 weather regions.
SHAPE_TO_ERA5 = {
    "north_america_2025": "NA_central",
    "canada_2025":        "NA_east",
    "mexico_2025":        "NA_west",

    "south_america_2025": "SA_north",

    "europe_2025":        "Europe_west",
    "russia_2025":        "Europe_east",
    "turkey_2025":        "Europe_east",
    "kazakhstan_2025":    "Europe_east",

    "china_2025":         "EastAsia",
    "japan_2025":         "EastAsia",
    "korea_2025":         "EastAsia",
    "india_2025":         "India",

    "singapore_2025":     "SEAsia",
    "philippines_2025":   "SEAsia",
    "malaysia_2025":      "SEAsia",
    "thailand_2025":      "SEAsia",

    "australia_2025":     "Australia",

    "south_africa_2025":  "Africa_south",
    "kenya_2025":         "Africa_north",
    "nigeria_2025":       "Africa_north",

    "iran_2025":          "MiddleEast",
    "gulf_2025":          "MiddleEast",
}


def main():

    if not BASE_WEIGHTS.exists():
        raise RuntimeError(
            f"Missing base weights: {BASE_WEIGHTS}"
        )

    if not COUNTRY_MAPPING.exists():
        raise RuntimeError(
            f"Missing country mapping: {COUNTRY_MAPPING}"
        )

    base = pd.read_csv(BASE_WEIGHTS)
    mapping = pd.read_csv(COUNTRY_MAPPING)

    required_base = {
        "region",
        "solar_weight",
        "wind_weight",
    }

    missing = required_base - set(base.columns)

    if missing:
        raise RuntimeError(
            f"Base weights missing columns: {sorted(missing)}"
        )

    required_mapping = {
        "demand_twh",
        "shape_id",
    }

    missing = required_mapping - set(mapping.columns)

    if missing:
        raise RuntimeError(
            f"Country mapping missing columns: {sorted(missing)}"
        )


    # --------------------------------------------------------
    # Normalize shape IDs
    # --------------------------------------------------------

    mapping["_shape_key"] = (
        mapping["shape_id"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.csv$", "", regex=True)
    )

    unmapped = sorted(
        set(mapping["_shape_key"])
        - set(SHAPE_TO_ERA5)
    )

    if unmapped:
        raise RuntimeError(
            "Unmapped shape IDs:\n  "
            + "\n  ".join(unmapped)
        )

    mapping["era5_region"] = (
        mapping["_shape_key"]
        .map(SHAPE_TO_ERA5)
    )

    mapping["demand_twh"] = pd.to_numeric(
        mapping["demand_twh"],
        errors="raise",
    )


    # --------------------------------------------------------
    # Aggregate represented demand into ERA5 regions
    # --------------------------------------------------------

    regional_demand = (
        mapping
        .groupby("era5_region")["demand_twh"]
        .sum()
    )

    total_demand = float(regional_demand.sum())

    if total_demand <= 0:
        raise RuntimeError(
            "Total represented demand is not positive"
        )


    # --------------------------------------------------------
    # Start with zero weights for every ERA5 region
    # --------------------------------------------------------

    weights = pd.Series(
        0.0,
        index=base["region"],
        dtype=float,
    )

    for region, demand in regional_demand.items():
        weights.loc[region] += demand / total_demand


    # --------------------------------------------------------
    # Redistribute broad-area demand across finer ERA5 boxes
    # using 2025 solar weights only WITHIN that broad area.
    #
    # This prevents arbitrary zero-weight subregions.
    # --------------------------------------------------------

    base_solar = (
        base
        .set_index("region")["solar_weight"]
    )

    def spread(group):
        total = float(weights.loc[group].sum())

        current = base_solar.loc[group]
        shares = current / current.sum()

        weights.loc[group] = total * shares


    spread(["NA_west", "NA_central", "NA_east"])
    spread(["SA_north", "SA_south"])
    spread(["Europe_west", "Europe_east"])
    spread(["Africa_north", "Africa_south"])


    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    weights = weights / weights.sum()


    # --------------------------------------------------------
    # Build output
    #
    # Solar = demand-distributed
    # Wind  = unchanged 2025 capacity-informed baseline
    # --------------------------------------------------------

    out = base.copy()

    out["solar_weight"] = (
        out["region"]
        .map(weights)
        .astype(float)
    )

    if out["solar_weight"].isna().any():
        raise RuntimeError(
            "Missing solar weight after regional mapping"
        )

    if not np.isclose(
        out["solar_weight"].sum(),
        1.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            "Solar weights do not sum to 1"
        )

    if not np.isclose(
        out["wind_weight"].sum(),
        1.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            "Wind weights do not sum to 1"
        )


    # --------------------------------------------------------
    # Write
    # --------------------------------------------------------

    out.to_csv(
        OUTPUT,
        index=False,
        float_format="%.12f",
    )


    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    comparison = pd.DataFrame({
        "region": out["region"],
        "solar_2025": base["solar_weight"],
        "solar_demand_distributed": out["solar_weight"],
        "wind_unchanged": out["wind_weight"],
    })

    print("=" * 78)
    print("DEMAND-DISTRIBUTED SOLAR GEOGRAPHY")
    print("=" * 78)

    print(
        comparison
        .sort_values(
            "solar_demand_distributed",
            ascending=False,
        )
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()
    print(
        "Represented demand:",
        f"{total_demand:,.3f} TWh"
    )

    print(
        "Solar weight sum:",
        f"{out['solar_weight'].sum():.12f}"
    )

    print(
        "Wind weight sum:",
        f"{out['wind_weight'].sum():.12f}"
    )

    print()
    print("Wrote:")
    print(f"  {OUTPUT}")

    print()
    print(
        "NOTE: solar geography follows represented electricity "
        "demand geography as a sensitivity case, not a 2038 forecast."
    )

    print(
        "NOTE: wind geography remains unchanged from the "
        "2025 capacity-informed baseline."
    )


if __name__ == "__main__":
    main()
