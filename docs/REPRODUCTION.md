# Reproduction

Run from the repository root in the reference environment. Use a fresh processing workspace; existing monthly checkpoints can be reused by reducers, so do not mix runs with different settings. The commands below are source-reviewed, not a newly executed full-year regression.

## Inputs

Stage the 2025 100 m U/V monthly NetCDF files directly under `raw/` (the original WEO wind reducers expect this layout). Stage solar inputs under `raw_solar/YYYYMM/`: 10 m U/V, 2 m temperature, accumulated surface solar radiation and direct radiation. Include the December 2024 radiation boundary files. Match the source checksum manifests in `provenance/raw/`; their `solar/` and `wind/` prefixes describe the archived inventory, not necessarily the runtime directory names. Verify hashes after mapping paths. Solar acquisition options include `python bin/download_era5_solar_month.py 01` and `python bin/download_era5_solar_range.py 1 12`; the latter requires AWS CLI. Acquire boundary and wind files separately from the documented archive; the solar range downloader alone is not a complete input acquisition workflow.

Use the supplied fractional land and offshore eligibility lookup tables in `config/`. Rebuilding these is optional and requires the geography dependencies, matching source geography and, for offshore, the GEBCO raster. Inspect the lookup builders' `--help` before rebuilding.

## WEO siting-envelope pathway

```sh
python bin/reduce_era5_solar_weo_range.py 1 12
python bin/build_era5_solar_weo_siting_envelopes_2025.py .
python bin/build_era5_solar_weo_siting_envelopes_2025_newcols_only_fast.py --root . --time-chunk 24

python bin/reduce_era5_wind_weo_2025_fractional_checkpointed.py --root . --year 2025
python bin/reduce_era5_wind_weo_siting_envelopes_2025.py --root . --year 2025
python bin/reduce_era5_wind_weo_siting_envelopes_2025_newcols_only_fast.py --root . --year 2025 --lat-chunk 80 --outdir processed_fine_wind_weo_onshore

python bin/reduce_era5_wind_weo_offshore_siting_envelopes_2025.py --root . --year 2025 --lat-chunk 80 --include-foundation-profiles
python bin/reduce_era5_wind_weo_offshore_siting_envelopes_2025_newcols_only_fast.py --root . --year 2025 --lat-chunk 120
```

The onshore fast fine path is a numerical-equivalence path, not a bitwise reproduction guarantee. The historical fine onshore reducer (`..._fine60_75_chunk20_rawwindfix.py`) uses chunk 20 and is retained for exact January reproduction. Offshore fast fine uses chunk 120 for exact January reproduction; its source default is 80. Do not silently change chunk sizes. Fine solar uses time chunk 24 as the source default; full-year hourly equivalence is not established here.

## Merge and handoff

Original and new-column outputs must remain separate until merged. The following produces separate staging files, leaving inputs intact:

```sh
mkdir -p processed_handoff
for spec in solar wind offshore; do
  case "$spec" in
    solar) base=processed_solar_weo_siting; fine=processed_fine_solar_weo; stem=weo-solar-siting; merger=merge_weo_new_envelope_columns.py ;;
    wind) base=processed_wind_weo_siting; fine=processed_fine_wind_weo_onshore; stem=weo-wind-siting; merger=merge_weo_wind_new_envelopes.py ;;
    offshore) base=processed_wind_weo_offshore_siting; fine=processed_fine_wind_weo_offshore; stem=weo-wind-offshore-siting; merger=merge_weo_wind_new_envelopes.py ;;
  esac
  python "bin/$merger" --base "$base/$stem-hourly-2025.csv" --new "$fine/$stem-hourly-2025.csv" --out "processed_handoff/$stem-hourly-2025.csv" || exit 1
  python bin_aux/merge_annual_envelopes.py --base "$base/$stem-annual-2025.csv" --new "$fine/$stem-annual-2025.csv" --out "processed_handoff/$stem-annual-2025.csv" || exit 1
done
```

Validate all 8,760 hourly timestamps, uniqueness, finite capacity factors in [0,1], expected region/envelope columns, and annual statistics against hourly means. Compare with historical canonical files before TPSS ingestion. The annual merge utility requires matching schemas and region/envelope keys; if schemas differ, stop and inspect rather than coercing them. The exact TPSS destination filenames and checksums must be established against the TPSS consumer during its migration.

## Historical pathway

The older monthly reducers, `bin_aux/stitch_*_original.py`, `merge_weather_original.py`, `merge_annual_original.py` and `build_tpss_weather_2025.py` are retained for historical reproduction. They are not substitutes for the WEO envelope products above. `build_tpss_weather_2025.py` consumes `processed/era5-cf-2025.csv` by default.

## Regression

Use a separately staged January workspace and an immutable historical reference:

```sh
python bin_aux/regression_wind_hourly_january.py --workspace /path/to/staged-workspace --reference /path/to/reference --test all --offshore-fine-chunk 120 --equivalence-tolerance 1e-6
```

The workspace must contain the expected staged January inputs; inspect the regression utility before staging. Do not point it at the production reference as its writable workspace.
