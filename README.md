# ERA5 weather processing

Reproducible preparation of 2025 hourly solar, onshore wind and offshore wind capacity-factor profiles for the Transition Pathway Stress Simulation (TPSS). Profiles represent seven WEO-style superregions on the 0.25-degree ERA5 grid. Siting envelopes describe resource-ranked eligible areas, not installed capacity or a deployment forecast. TPSS performs its own capacity allocation and dispatch; this repository does not establish grid feasibility.

## Environment

Reference: Python 3.11.9, macOS x86_64. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Optional: install `requirements-geography.txt` to rebuild geographic lookups, or `requirements-download.txt` for the S3 download tools. The HTTPS solar downloader uses the standard library. No CDS API client is required. The two historical lockfiles record the original and regression environments; they are evidence, not cross-platform installation guarantees.

## Layout

| Path | Purpose |
|---|---|
| `bin/` | Processing, acquisition and profile merge scripts |
| `bin_aux/` | Historical stitching, audit and regression utilities |
| `config/` | Geographic lookups, regional weights and Natural Earth cache |
| `provenance/` | Source checksums and scientific audit tables |
| `logs/` | Historical processing and regression evidence |
| `raw/`, `raw_solar/` | Local weather inputs, excluded from Git |
| `processed*/` | Local regenerable outputs, excluded from Git |

See [reproduction](docs/REPRODUCTION.md), [data provenance](docs/DATA_PROVENANCE.md), and [validation](docs/VALIDATION.md). Preserve original inputs and historical references; use separate output directories for experiments. The source migration manifest records the reviewed bundle, not the raw weather inventory.
