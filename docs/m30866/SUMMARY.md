# SPH-ACOUSTIC-WAVE-TUBE — R3 verification (mission 30866)

**Anchor**: BENCH-SPH-ACOUSTIC-WAVE-TUBE (1D linear acoustic wave in a periodic tube)
**Verdict**: PASS (max |rel_err| = 0.8556% < 2% tolerance)
**Report**: published (ID 29411)

## What this round did
Continuation of the benchmark line (m30810 = R1 solver+benchmark, m30840 = R2
verification).  This round (m30866) re-verified the previous round's PASS with
independent first-principles evidence and refreshed the round metadata:

1. **Re-run** `benchmarks/acoustic_wave_tube/run.py` (repro_cmd) — reproduces
   c_measured = 19.8289 / 19.9778 m/s (40/80 p/wl), rel_err -0.86% / -0.11%,
   both < 2% tol.  Verdict PASS.
2. **Independent modified-wavenumber check** — applying the discrete SPH
   symmetric-pressure gradient to the sinusoidal initial state gives
   k_eff/k = 0.9910 (40) / 0.9988 (80), i.e. predicted wave-speed errors
   -0.90% / -0.12%, matching the measured -0.86% / -0.11% in sign and
   magnitude.  The benchmark result is a genuine numerical-dispersion effect
   of the discrete gradient, not a measurement artifact.
3. **New regression test** `test_modified_wavenumber_consistent_with_wave_speed`
   in `tests/test_acoustic_wave_tube.py` (10 tests pass) — locks in the
   first-principles consistency between the discrete-gradient modified
   wavenumber and the measured wave speed.
4. **Reporting fix** — `wall_seconds` is now per-resolution (0.18 s / 0.68 s)
   instead of the total loop time assigned to every run.
5. **Round metadata** — run.py / generate_report.py / results.json /
   verdict.json / report.json updated to mission_id=30866, round=3.

## Convergence (independent re-run)
| lambda/dx | kh   | c_measured (m/s) | rel_err vs c0 |
|-----------|------|------------------|---------------|
| 20        | 0.408| 19.2382          | -3.81%        |
| 40        | 0.204| 19.8289          | -0.86%        |
| 80        | 0.102| 19.9778          | -0.11%        |
| 160       | 0.051| 20.0168          | +0.08%        |
| 320       | 0.026| 20.0263          | +0.13%        |

|err| decreases monotonically 20→160 p/wl (kernel modified-wavenumber
dominated); at 320 p/wl the error floor is the RK2/Lagrangian phase error
(+0.13%, still inside tolerance).

## Reference values (unchanged, correct)
- c0 = 20.0 m/s (Tait-EOS sound speed, Lighthill 1978 Sec. 1)
- T = 0.05 s (lambda/c0)
- omega = 125.6637 rad/s (c0 k)

## Artifacts
- `benchmarks/acoustic_wave_tube/run.py` (one-shot repro)
- `benchmarks/acoustic_wave_tube/results.json` / `verdict.json` (mission 30866)
- `benchmarks/acoustic_wave_tube/report.json` + `figures/acoustic_wave_tube_R3.png`
- `tests/test_acoustic_wave_tube.py` (10 tests)
