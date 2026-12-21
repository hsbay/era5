from pathlib import Path
import calendar
import pandas as pd
import argparse

base = Path("processed")
regions = [
    "NA_west", "NA_central", "NA_east",
    "SA_north", "SA_south",
    "Europe_west", "Europe_east",
    "Africa_north", "Africa_south",
    "India", "EastAsia", "SEAsia",
    "Australia", "MiddleEast",
]

ok = True

parser = argparse.ArgumentParser()
parser.add_argument("start_month", type=int)
parser.add_argument("end_month", type=int)
args = parser.parse_args()

for month in range(args.start_month, args.end_month + 1):
    ym = f"2025{month:02d}"
    path = base / f"era5-solar-cf-{ym}.csv"

    print()
    print("=" * 68)
    print(ym)

    if not path.exists():
        print("FAIL: missing", path)
        ok = False
        continue

    df = pd.read_csv(path, parse_dates=["timestamp"])

    expected_rows = calendar.monthrange(2025, month)[1] * 24
    expected_cols = [f"solar_cf_{r}" for r in regions]

    problems = []

    if len(df) != expected_rows:
        problems.append(
            f"rows {len(df)} != expected {expected_rows}"
        )

    if df["timestamp"].duplicated().any():
        problems.append("duplicate timestamps")

    if df.isna().any().any():
        problems.append(
            f"{int(df.isna().sum().sum())} missing cells"
        )

    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")

    for col in expected_cols:
        if col not in df.columns:
            continue
        if (df[col] < 0).any() or (df[col] > 1).any():
            problems.append(f"{col} outside 0..1")

    print("rows: ", len(df), "/", expected_rows)
    print("first:", df["timestamp"].iloc[0])
    print("last: ", df["timestamp"].iloc[-1])

    if problems:
        ok = False
        print("FAIL:")
        for p in problems:
            print("  ", p)
    else:
        print("PASS")

print()
print("=" * 68)
print("Monthy Batch QA:", "PASS" if ok else "FAIL")
