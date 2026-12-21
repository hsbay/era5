from pathlib import Path
import pandas as pd

base = Path("processed")

files = [
    base / f"era5-solar-cf-2025{m:02d}.csv"
    for m in range(1, 13)
]

parts = []

for p in files:
    print("reading", p)
    df = pd.read_csv(p, parse_dates=["timestamp"])
    parts.append(df)

out = pd.concat(parts, ignore_index=True)

out = out.sort_values("timestamp").reset_index(drop=True)

expected = pd.date_range(
    "2025-01-01 00:00:00",
    "2026-01-01 00:00:00",
    inclusive="left",
    freq="h",
)

print()
print("rows:", len(out))
print("first:", out["timestamp"].iloc[0])
print("last: ", out["timestamp"].iloc[-1])
print("duplicates:", int(out["timestamp"].duplicated().sum()))
print("missing cells:", int(out.isna().sum().sum()))

actual = pd.DatetimeIndex(out["timestamp"])

print("missing timestamps:", len(expected.difference(actual)))
print("extra timestamps:", len(actual.difference(expected)))

cfcols = [c for c in out.columns if c.startswith("solar_cf_")]

bad = []
for c in cfcols:
    mn = out[c].min()
    mx = out[c].max()
    if mn < 0 or mx > 1:
        bad.append((c, mn, mx))

print("CF bound violations:", bad)

if (
    len(out) != 8760
    or out["timestamp"].duplicated().any()
    or out.isna().any().any()
    or len(expected.difference(actual)) != 0
    or len(actual.difference(expected)) != 0
    or bad
):
    raise SystemExit("FULL-YEAR SOLAR QA FAILED")

outfile = base / "era5-solar-cf-2025.csv"
out.to_csv(outfile, index=False)

print()
print("FULL-YEAR SOLAR QA: PASS")
print("wrote:", outfile)

print()
print("Regional annual means:")
for c in cfcols:
    print(f"{c:28s} {out[c].mean():.5f}")
