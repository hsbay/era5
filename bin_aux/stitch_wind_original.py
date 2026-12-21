from pathlib import Path
import csv
from datetime import datetime, timedelta

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "processed"

files = sorted(PROCESSED.glob("era5-wind-cf-2025??.csv"))

if len(files) != 12:
    raise RuntimeError(
        f"Expected 12 monthly files, found {len(files)}:\n"
        + "\n".join(str(p) for p in files)
    )

out_path = PROCESSED / "era5-wind-cf-2025.csv"

header = None
rows = []

for path in files:
    print("Reading:", path.name)

    with path.open(newline="") as f:
        reader = csv.reader(f)
        this_header = next(reader)

        if header is None:
            header = this_header
        elif this_header != header:
            raise RuntimeError(
                f"Header mismatch in {path.name}"
            )

        rows.extend(reader)

print()
print("Monthly files:", len(files))
print("Total rows:", len(rows))

if len(rows) != 8760:
    raise RuntimeError(
        f"Expected 8760 rows, got {len(rows)}"
    )

# Verify hourly chronology.
times = [
    datetime.strptime(
        row[0],
        "%Y-%m-%d %H:%M:%S"
    )
    for row in rows
]

expected_start = datetime(2025, 1, 1, 0, 0, 0)
expected_end = datetime(2025, 12, 31, 23, 0, 0)

if times[0] != expected_start:
    raise RuntimeError(
        f"Bad first timestamp: {times[0]}"
    )

if times[-1] != expected_end:
    raise RuntimeError(
        f"Bad last timestamp: {times[-1]}"
    )

for i in range(1, len(times)):
    if times[i] - times[i - 1] != timedelta(hours=1):
        raise RuntimeError(
            f"Timestamp discontinuity between "
            f"{times[i - 1]} and {times[i]}"
        )

with out_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print()
print("Chronology: continuous hourly 2025")
print("First:", times[0])
print("Last: ", times[-1])
print("Wrote:", out_path)
