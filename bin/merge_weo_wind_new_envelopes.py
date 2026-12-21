#!/usr/bin/env python3
from pathlib import Path
import argparse
import pandas as pd

NEW_PCTS = [61,62,63,64,65,66,67,68,69,71,72,73,74,75]
REGIONS = [
    "North America",
    "Central and South America",
    "Europe",
    "Africa",
    "Middle East",
    "Eurasia",
    "Asia Pacific",
]
NEW_COLS = [f"{r}__top{p:02d}" for r in REGIONS for p in NEW_PCTS]

def main():
    ap = argparse.ArgumentParser(description="Merge new 61-69/71-75 WEO wind envelope columns into an existing canonical hourly CSV.")
    ap.add_argument("--base", type=Path, required=True, help="Existing canonical hourly wind siting CSV")
    ap.add_argument("--new", type=Path, required=True, help="New-columns-only hourly CSV")
    ap.add_argument("--out", type=Path, required=True, help="Merged output CSV")
    args = ap.parse_args()

    base = pd.read_csv(args.base, parse_dates=["timestamp"])
    new = pd.read_csv(args.new, parse_dates=["timestamp"])

    if not base["timestamp"].equals(new["timestamp"]):
        raise RuntimeError("Base and new files have different timestamp chronology")

    missing = [c for c in NEW_COLS if c not in new.columns]
    if missing:
        raise RuntimeError(f"New file missing {len(missing)} expected columns, e.g. {missing[:5]}")

    # Drop any pre-existing copies so reruns are deterministic.
    base = base.drop(columns=[c for c in NEW_COLS if c in base.columns], errors="ignore")
    merged = pd.concat([base.reset_index(drop=True), new[NEW_COLS].reset_index(drop=True)], axis=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False, float_format="%.8f")
    print(f"Wrote {args.out}")
    print(f"Rows: {len(merged):,}; added columns: {len(NEW_COLS)}")

if __name__ == "__main__":
    main()
