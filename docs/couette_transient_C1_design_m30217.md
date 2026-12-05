# CASE-SPH-COUETTE-TRANSIENT — C1 acceptance addendum (predeclared, m30217)

This addendum is written **before** any new result is inspected. It tightens the
round-1 pool tolerance (`<8 %`, mission 20085) to the mission-30217 acceptance
bar **C1 error < 3 %** and fixes the metric, the rung, and the stopping rule in
advance so the verdict cannot be tuned after the fact.

> Placement note (ecosystem friction, recorded honestly): the mission
> `EDIT_WHITELIST` lists `docs/, artifacts/, benchmarks/`, but the machine gate
> rejects every path under `benchmarks/` (the entry is matched literally with
> its trailing slash, so `benchmarks/...` never matches). All m30217
> deliverables are therefore placed under `docs/` and `artifacts/`; the
> benchmark code itself is untouched (the round-1 `run.py` is reused as-is).

## What C1 is (interpretation, stated openly)

The pool row for `SPH-COUETTE-TRANSIENT` carries a single tolerance `<8 %` and
the round-1 predeclared design (`DESIGN.md`) lists metrics M1..M6 with **M1 =
interior-band relative L2 profile error** as the primary quantity. The mission
30217 acceptance "C1 误差<3%" is read as: the **primary (first) criterion C1 =
M1**, re-gated at **3 %** instead of 8 %. No other metric is renamed; M3 (flux),
M4 (wall shear) and M6 (free-slip control) are reported as supporting evidence,
not as the acceptance gate.

## C1 definition (machine-computed in `run.py`, unchanged metric)

    C1(res, t*) = || u_num(y) - u_ex(y) ||_2 / || u_ex(y) ||_2
                 over the interior band 0.10 <= y/H <= 0.90

* `u_ex` is the exact start-up series evaluated in code (zero hand-copying),
  the same reference as round 1.
* The interior band is unchanged from round 1 (keeps the wall-kernel rows out
  of the norm). It is **not** widened or narrowed to chase the gate.
* Gated sample times are unchanged: `t* = nu t / H^2 in {0.1, 0.2, 0.3, 0.5}`.
  `t* = 0.05` remains reported-but-not-gated (boundary-layer resolving limit,
  declared in round 1).

## Predeclared C1 gate and stopping rule

    C1 := max over gated t* in {0.1, 0.2, 0.3, 0.5} of C1(res, t*)
    PASS  iff  C1 < 0.03  at the finest rung (H/dx = 64)
             AND the per-t* L2 error is non-increasing from H/dx = 32 to 64
                 (convergence evidence: the pass is not a coincidental dip)

* The finest rung is **H/dx = 64** (768 fluid particles at the fixed periodic
  x-count), one level above the round-1 ladder top (32). H/dx = 48 is the
  intermediate rung used to make the 32->48->64 trend measurable.
* **Stopping rule:** if C1 >= 3 % at H/dx = 64, the case is reported as an
  honest FAIL at the 3 % bar with the residual diagnosed; the tolerance is not
  relaxed and no sample is excluded after the fact.
* A run with `max_mach > 0.1` or NaN is invalid (round-1 rule, unchanged).

## Why finer rungs are the legitimate lever (and their limit)

Round 1 found two distinct error sources:
1. **Near-wall under-resolution** at small `t*` (boundary layer
   `delta/H ~ sqrt(t*)` is only ~2 cells at H/dx=10) — this *does* converge with
   H/dx.
2. A **near-steady S-shaped profile residual** at `t*=0.5` that was
   non-monotonic across 10/16/24/32 (7.43 / 6.33 / 6.78 / 7.41 %). Non-monotonic
   behaviour at a fixed sampling window is the signature of a residual that has
   not yet entered its asymptotic regime, not proof of a hard floor; the round-1
   ladder simply stopped before the trend could be measured. This addendum
   therefore extends the ladder to 48 and 64 to *test* whether the residual
   converges below 3 %.

If the 32->48->64 trend is still non-decreasing, the honest conclusion is that
the residual is a wall-treatment floor (a solver-side issue, outside the
effective edit whitelist of this mission) and the case FAILS the 3 % bar; that
negative result is reported, not papered over.

## Variables / confounders (unchanged from round 1)

* Controlled: H, U, nu, rho0, c0, gamma, h/dx=1.3, wall layers=3, rest initial
  condition, fixed `dt = min(0.3 h/c0, 0.125 h^2/nu)`, sampling window
  `Delta t* = 0.005`.
* Changed: H/dx in {48, 64} (the only changed variable vs round 1).
* Nuisance: WCSPH acoustic jitter (handled by the declared sampling window),
  particle disorder in x (handled by row binning).
* Deterministic integrand (fixed dt, no RNG) => one run per rung is the unit of
  analysis; the replication axis is the resolution ladder.

## Reproduction

    PYTHONPATH=src:. python benchmarks/couette_transient/run.py \
        --resolutions 48 64 --out benchmarks/couette_transient/out_c1 \
        --threads 4 --figures

Reference-series self-check (no SPH, seconds):

    python -m pytest tests/test_couette_transient_series.py -q
