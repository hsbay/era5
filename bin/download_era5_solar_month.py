#!/usr/bin/env python3

from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_solar"

CATALOG_BASE = (
    "https://thredds.rda.ucar.edu/thredds/catalog/"
    "files/g/d633000"
)

FILE_BASE = (
    "https://thredds.rda.ucar.edu/thredds/fileServer/"
)

FIELDS = {
    "ssrd": {
        "group": "e5.oper.fc.sfc.accumu",
        "needle": "_169_ssrd.",
    },
    "fdir": {
        "group": "e5.oper.fc.sfc.accumu",
        "needle": "_021_fdir.",
    },
    "t2m": {
        "group": "e5.oper.an.sfc",
        "needle": "_167_2t.",
    },
    "u10": {
        "group": "e5.oper.an.sfc",
        "needle": "_165_10u.",
    },
    "v10": {
        "group": "e5.oper.an.sfc",
        "needle": "_166_10v.",
    },
}


def fetch_catalog(group, yyyymm):
    url = f"{CATALOG_BASE}/{group}/{yyyymm}/catalog.xml"

    print("Catalog:", url)

    req = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urlopen(req, timeout=60) as r:
        return r.read()


def catalog_paths(xml_bytes):
    root = ET.fromstring(xml_bytes)

    paths = []

    for elem in root.iter():
        path = elem.attrib.get("urlPath")
        if path:
            paths.append(path)

    return paths


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print("Already present:", dest.name)
        return

    tmp = dest.with_suffix(dest.suffix + ".part")

    print("Downloading:")
    print(" ", url)
    print(" ->", dest)

    req = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urlopen(req, timeout=120) as src, tmp.open("wb") as dst:
        shutil.copyfileobj(
            src,
            dst,
            length=8 * 1024 * 1024,
        )

    tmp.replace(dest)

    print(
        "Downloaded:",
        dest.name,
        f"{dest.stat().st_size / 1024**3:.2f} GiB",
    )


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: download_era5_solar_month.py MM"
        )

    month = sys.argv[1].zfill(2)

    if month not in {
        f"{m:02d}" for m in range(1, 13)
    }:
        raise SystemExit("Month must be 01..12")

    yyyymm = f"2025{month}"

    outdir = RAW / yyyymm
    outdir.mkdir(parents=True, exist_ok=True)

    print()
    print("ERA5 SOLAR INPUT DOWNLOAD:", yyyymm)
    print()

    for label, spec in FIELDS.items():
        xml = fetch_catalog(
            spec["group"],
            yyyymm,
        )

        paths = catalog_paths(xml)

        matches = [
            p
            for p in paths
            if spec["needle"] in Path(p).name
        ]

        print()
        print(label, "matches:", len(matches))

        for p in matches:
            print(" ", Path(p).name)

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one {label} file "
                f"for {yyyymm}; found {len(matches)}"
            )

        path = matches[0]

        url = FILE_BASE + path
        dest = outdir / Path(path).name

        download(url, dest)

    print()
    print("Finished:", yyyymm)


if __name__ == "__main__":
    main()
