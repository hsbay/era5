#!/usr/bin/env python3

from pathlib import Path
import shutil
import subprocess

YEAR = 2025
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_solar"


FIELDS = {
    "ssrd": ("e5.oper.fc.sfc.accumu", "_169_ssrd."),
    "fdir": ("e5.oper.fc.sfc.accumu", "_021_fdir."),
    "u10":  ("e5.oper.an.sfc", "_165_10u."),
    "v10":  ("e5.oper.an.sfc", "_166_10v."),
    "t2m":  ("e5.oper.an.sfc", "_167_2t."),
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

    run([
        AWS, "s3", "cp", "--no-sign-request",
        prefix + name,
        str(tmp),
    ])

    tmp.rename(dest)


def get_month(month):
    ym = f"{YEAR}{month:02d}"
    dest = RAW / ym

    print()
    print("=" * 72)
    print("DOWNLOADING", ym)
    print("=" * 72)

    groups = {}

    for field, (group, needle) in FIELDS.items():
        prefix = f"s3://nsf-ncar-era5/{group}/{ym}/"

        if group not in groups:
            groups[group] = (prefix, list_names(prefix))

        prefix, names = groups[group]

        matches = [
            n for n in names
            if needle in n and n.endswith(".nc")
        ]

        expected = 2 if field in {"ssrd", "fdir"} else 1

        if len(matches) != expected:
            raise RuntimeError(
                f"{ym} {field}: expected {expected} files, "
                f"found {len(matches)}: {matches}"
            )

        for name in sorted(matches):
            download(prefix, name, dest)


for month in range(2, 13):
    get_month(month)

print()
print("Solar downloads February-December complete.")
