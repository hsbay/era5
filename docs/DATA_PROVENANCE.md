# Data provenance and distribution

| Source | Role | Recorded version / location |
|---|---|---|
| ECMWF / Copernicus ERA5, distributed by NSF NCAR | Hourly meteorology | 2025, plus December 2024 radiation boundary; `https://thredds.rda.ucar.edu/thredds/`, `s3://nsf-ncar-era5/` |
| Natural Earth | Country geography | 1:50m admin-0 countries, version 5.1.1; cached source README and version file |
| GEBCO | Offshore bathymetry and coastal eligibility | GEBCO 2026, 15 arc-second grid; `https://www.gebco.net/` |
| WEO-style regional mapping and project weights | Regional aggregation | Local lookup and weight files in `config/` |

The offshore lookup builder aggregates GEBCO to 0.05 degrees before mapping to the ERA5 grid. Default eligibility parameters are 10–300 km from coast, 10–1,000 m depth, with 60 m fixed-bottom depth threshold. These are modeled eligibility criteria, not a permitting or environmental suitability determination.

Raw source SHA-256 manifests are under `provenance/raw/`. Preserve the boundary supplement and avoid duplicate counting when checking the combined inventory. Scientific audit tables are organized by geography, solar, onshore and offshore. Historical logs retain the paths and environment of the original execution; they are evidence rather than portable commands.

## Distribution boundary

Raw weather, bathymetry rasters, generated profiles and intermediate arrays are excluded from the source baseline. Natural Earth generally provides public-domain data; retain its bundled metadata. ERA5 and GEBCO attribution and applicable data terms must be checked against the exact source releases before external redistribution. The archive reviewed here does not establish the complete license chain for all derived lookup tables, regional weights or WEO-related material. Do not infer permission from public download access or from Git inclusion. No project software license is assigned by this document. Keep the initial baseline local/private until publication permissions and required attribution have been established.
