from pathlib import Path
import pandas as pd

root = Path("IN/era5_resource")

jobs = [
    # output/current, old/pre-expand
    (
        root / "weo-solar-siting-annual-2025.csv",
        root / "weo-solar-siting-annual-2025-pre-expand.csv",
    ),
    (
        root / "weo-wind-siting-annual-2025.csv",
        root / "weo-wind-siting-annual-2025-pre-expand.csv",
    ),
    (
        root / "weo-wind-offshore-siting-annual-2025.csv",
        root / "weo-wind-offshore-siting-annual-2025-pre-expand.csv",
    ),
]

for fine_path, old_path in jobs:
    fine = pd.read_csv(fine_path)
    old = pd.read_csv(old_path)

    # Find the envelope-label column.
    if "envelope" in fine.columns:
        label_col = "envelope"
    elif "siting_label" in fine.columns:
        label_col = "siting_label"
    else:
        raise RuntimeError(
            f"{fine_path.name}: cannot identify envelope column; "
            f"columns={list(fine.columns)}"
        )

    if "weo_region" not in fine.columns:
        raise RuntimeError(
            f"{fine_path.name}: missing weo_region"
        )

    # Fine rows come second, so if there ever is overlap,
    # the newly generated value wins.
    merged = pd.concat([old, fine], ignore_index=True)

    merged = (
        merged
        .drop_duplicates(
            subset=["weo_region", label_col],
            keep="last"
        )
        .sort_values(["weo_region", label_col])
        .reset_index(drop=True)
    )

    merged.to_csv(fine_path, index=False)

    print(
        f"{fine_path.name}: "
        f"old={len(old)}, fine={len(fine)}, merged={len(merged)}"
    )

    labels = sorted(merged[label_col].astype(str).unique())
    print("  labels:", labels)

