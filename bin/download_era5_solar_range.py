#!/usr/bin/env python3

from pathlib import Path
import argparse
import shutil
import subprocess

YEAR = 2025

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_solar"


FIELDS = {
    "ssrd": ("e5.oper.fc.sfc.accumu", "_169_ssrd.", 2),
    "fdir": ("e5.oper.fc.sfc.accumu", "_021_fdir.", 2),
    "u10":  ("e5.oper.an.sfc", "_165_10u.", 1),
    "v10":  ("e5.oper.an.sfc", "_166_10v.", 1),
    "t2m":  ("e5.oper.an.sfc", "_167_2t.", 1),
}


def run(cmd, capture=False):
    print("+", " ".join(cmd), flush=True)

    if capture:
        return subprocess.run(
            cmd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout

    subprocess.run(cmd, check=True)
    return ""


def aws_path():
    p = shutil.which("aws")

    if p:
        return p


    raise SystemExit("AWS CLI not found in PATH")


AWS = aws_path()


def list_names(prefix):
    out = run(
        [AWS, "s3", "ls", "--no-sign-request", prefix],
        capture=True,
    )

    names = []

    for line in out.splitlines():
        parts = line.split()
        if parts:
            names.append(parts[-1])

    return names


def download(prefix, name, destdir):
    destdir.mkdir(parents=True, exist_ok=True)

    dest = destdir / name

    if dest.exists() and dest.stat().st_size > 1_000_000:
        print("  already present:", dest.name)
        return

    tmp = dest.with_suffix(dest.suffix + ".part")

    if tmp.exists():
        tmp.unlink()

    run([
        AWS,
        "s3",
        "cp",
        "--no-sign-request",
        prefix + name,
        str(tmp),
    ])

    tmp.rename(dest)


def download_month(month):
    ym = f"{YEAR}{month:02d}"
    dest = RAW / ym

    print()
    print("=" * 72)
    print("DOWNLOADING", ym)
    print("=" * 72)

    catalogs = {}

    for field, (group, needle, expected) in FIELDS.items():

        prefix = f"s3://nsf-ncar-era5/{group}/{ym}/"

        if group not in catalogs:
            catalogs[group] = list_names(prefix)

        names = catalogs[group]

        matches = sorted(
            n for n in names
            if needle in n and n.endswith(".nc")
        )

        if len(matches) != expected:
            raise RuntimeError(
                f"{ym} {field}: expected {expected} file(s), "
                f"found {len(matches)}: {matches}"
            )

        for name in matches:
            download(prefix, name, dest)

    print("Completed", ym)


def main():
    ap = argparse.ArgumentParser(
        description="Download ERA5 solar/PV weather inputs by month range."
    )

    ap.add_argument(
        "start_month",
        type=int,
        help="First month, 1-12",
    )

    ap.add_argument(
        "end_month",
        type=int,
        help="Last month, 1-12",
    )

    args = ap.parse_args()

    if not 1 <= args.start_month <= 12:
        raise SystemExit("start_month must be 1..12")

    if not 1 <= args.end_month <= 12:
        raise SystemExit("end_month must be 1..12")

    if args.start_month > args.end_month:
        raise SystemExit(
            "start_month must be <= end_month"
        )

    for month in range(args.start_month, args.end_month + 1):
        download_month(month)

    print()
    print(
        f"Download complete: "
        f"{YEAR}-{args.start_month:02d} through "
        f"{YEAR}-{args.end_month:02d}"
    )


if __name__ == "__main__":
    main()
