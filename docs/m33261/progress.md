# m33261 progress note

## Status (2026-12-19)

Verification suite (papers/tensorsph-verification-suite/) built:
- run.py: six-benchmark collector (reads solver outputs, zero hand-typing)
- data/results/*.json: per-benchmark ladder + verdict
- data/unified_table.json: six-row table
- sha256.json: artifact registry

Benchmarks:
- lamb_oseen: PASS (2 levels; 3rd dx=0.0125 on cluster cj13242)
- poiseuille_womersley: PASS (3 levels)
- stokes_first: PASS (3 levels: H/dx=24/32/40)
- couette_transient: PASS (4 levels)
- sedov: FAIL (3 levels: n=10000/20000/40000, rho_ratio 35.7-50% off)
- noh: NOT_SUPPORTED (zero-pressure WCSPH unstable, energy_rel=2.98e27)

Cluster jobs:
- cj13226: lamb_oseen 3-res run (succeeded, results in runs/ but gitignored)
- cj13228: sedov ladder (succeeded, results copied to benchmark dir)
- cj13242: lamb_oseen re-run with non-gitignored out (queued)

Next: fetch cj13242 results, update lamb_oseen collector, finalize report.
