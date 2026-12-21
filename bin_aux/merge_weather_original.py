from pathlib import Path
import pandas as pd

base = Path("processed")

solar_path = base / "era5-solar-cf-2025.csv"
wind_path  = base / "era5-wind-cf-2025.csv"
out_path   = base / "era5-cf-2025.csv"

solar = pd.read_csv(solar_path, parse_dates=["timestamp"])
wind  = pd.read_csv(wind_path,  parse_dates=["timestamp"])

print("solar rows:", len(solar))
print("wind rows: ", len(wind))

if len(solar) != 8760:
    raise RuntimeError(f"solar rows != 8760: {len(solar)}")

if len(wind) != 8760:
    raise RuntimeError(f"wind rows != 8760: {len(wind)}")

if solar["timestamp"].duplicated().any():
    raise RuntimeError("duplicate solar timestamps")

if wind["timestamp"].duplicated().any():
    raise RuntimeError("duplicate wind timestamps")

merged = solar.merge(
    wind,
    on="timestamp",
    how="outer",
    validate="one_to_one",
    indicator=True,
)

if not (merged["_merge"] == "both").all():
    print(merged.loc[merged["_merge"] != "both", ["timestamp", "_merge"]])
    raise RuntimeError("solar/wind timestamp mismatch")

merged = merged.drop(columns="_merge").sort_values("timestamp").reset_index(drop=True)

expected = pd.date_range(
    "2025-01-01 00:00:00",
    "2026-01-01 00:00:00",
    inclusive="left",
    freq="h",
)

actual = pd.DatetimeIndex(merged["timestamp"])

if not actual.equals(expected):
    raise RuntimeError("merged timestamp sequence mismatch")

if merged.isna().any().any():
    raise RuntimeError(
        f"merged file has {int(merged.isna().sum().sum())} missing cells"
    )

cfcols = [
    c for c in merged.columns
    if c.startswith("solar_cf_") or c.startswith("wind_cf_")
]

bad = []
for c in cfcols:
    mn = merged[c].min()
    mx = merged[c].max()
    if mn < 0 or mx > 1:
        bad.append((c, mn, mx))

if bad:
    raise RuntimeError(f"CF bounds failed: {bad}")

merged.to_csv(out_path, index=False)

print()
print("MERGED WEATHER QA: PASS")
print("rows:", len(merged))
print("first:", merged["timestamp"].iloc[0])
print("last: ", merged["timestamp"].iloc[-1])
print("columns:", len(merged.columns))
print("wrote:", out_path)
