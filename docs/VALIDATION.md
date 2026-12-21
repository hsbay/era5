# Validation record

Historical evidence retained in the migration bundle:

| Test | Result |
|---|---|
| January solar raw reduction | Completed, 744 hours; numerical equivalence not established by this log alone |
| Solar annual cell CF and original/fine envelope weights | PASS; fine weights 24,427,284 exact comparisons |
| Original/fine onshore and offshore envelope selection | PASS within recorded tolerances |
| January raw onshore and offshore wind | PASS; exact checkpoint comparison |
| January original onshore hourly profiles | Exact reproduction |
| January historical fine onshore hourly profiles | Exact reproduction |
| January fast fine onshore hourly profiles | Equivalence, max absolute CF error 3.5e-7, tolerance 1e-6 |
| January original offshore hourly profiles | Exact reproduction |
| January fast fine offshore, initial test | FAIL exact comparison, max absolute CF error 8.4e-7 |
| January fast fine offshore, chunk 120 | PASS; 72,912 exact comparisons, byte-identical CSV |

Evidence: `logs/audit-solar-envelope-weights-*`, `logs/audit-wind-envelope-selection-*`, `logs/regression-wind-january-*`, `logs/regression-wind-hourly-january-*`, `logs/regression-offshore-fine-chunk120-*`, and `provenance/solar/regression/solar-january-regression.log`.

The failed offshore test remains part of the record; the later chunk-120 test resolves that tested discrepancy. Exact numerical equality, byte equality and bounded equivalence are distinct claims. These tests precede final portability edits. The migrated source passed AST parsing for all 35 Python scripts, and the local path scan reported no machine-specific paths in executable source. A clean-environment install and full-year raw-to-handoff regeneration have not been executed as part of this documentation review. No claim of cross-platform bitwise reproducibility is made.

TPSS v15e is a separate consumer baseline: its copperplate adequacy tests do not independently validate ERA5 weather processing or real transmission feasibility.
