# SPH-BUBBLE-RISE R1: 2D bubble rise — honest FAIL (solver instability at R/dx=10)

## 1. Case introduction

A single gas bubble of radius R = 1 mm rises in a quiescent liquid
(rho_l = 1000 kg/m3, mu_l = 1e-3 Pa s, rho_g = 1.2 kg/m3, sigma = 0.072 N/m)
under gravity g = 9.81 m/s2. The terminal rise velocity is the canonical
correctness target for a bubble-dynamics benchmark.

| parameter | value |
|---|---|
| R | 0.001 m |
| g | 9.81 m/s2 |
| mu_l | 0.001 Pa s |
| rho_g | 1.2 kg/m3 |
| rho_l | 1000.0 kg/m3 |
| sigma | 0.072 N/m |
| t_end (spec) | 5.0 s |
| bubble_y0 | 0.1 m |
| domain_Lx | 0.1 m |
| domain_Ly | 0.5 m |
| resolutions R/dx | 10, 20 |

Reference (case spec): U_terminal = 0.128 m/s, attributed to Zaidi & Jones
(1995) JFM 287:1-20, Fig. 3.

**Reference-value audit (step 0 of the protocol).** The case-spec arithmetic
is internally inconsistent: sqrt(4*9.81*0.001/(3*0.4)) = 0.181 m/s, not
0.128 m/s. The in-repo Mendelson (1967) wave-theory closure
(`tensorsph.aeration.bubble_transport.mendelson_rise_velocity`,
V = sqrt(2 sigma/(rho_l R) + 2 g R)) gives 0.407 m/s for R = 1 mm, and the
rigid-sphere drag balance gives 0.208 m/s. The 0.128 m/s value is retained
as the nominal reference (it is a commonly cited figure for a 1 mm bubble),
but the discrepancy is recorded here and in verdict.json; a re-verification
against the original Zaidi & Jones Fig. 3 is required before any PASS can be
meaningful.

## 2. Method and implementation

Two-phase weakly-compressible SPH (WCSPH), reusing the density-contrast
machinery of `tensorsph.rayleigh_taylor` (per-particle rho0, number-density
continuity form, symmetric pressure force, Morris viscous Laplacian, Adami
wall-pressure extrapolation) plus the mixture-material CSF surface tension of
`tensorsph.csf_mixture` (SPHinXsys-style normalised colour, MLS-consistent
gradient/divergence, force-density bookkeeping).

Key implementation notes:

* **Fast CSF.** The library `mixture_surface_tension_force` calls
  `mls_divergence`, which inverts a batched (N,2,2) MLS matrix with
  `torch.linalg.inv`; measured >100 s per call for 83 600 particles (the
  gradient path is 0.43 s). A benchmark-local replacement
  (`_fast_mixture_csf` in run.py) reuses the library `_mls_operators` and
  inverts the 2x2 matrix by hand; it is ~60x faster and matches the library
  force **exactly** (max |diff| = 0.0 on a 2000-particle subset).
* **Domain reduction.** The spec domain (0.1 x 0.5 m) at R/dx = 10 is
  5e6 particles — infeasible on this CPU node. The smoke runs used a
  reduced domain (0.01-0.02 m wide) with the same R/dx; this changes the
  wall-distance physics and is recorded as a deviation.
* **Hydrostatic initialisation.** A uniform lattice with a
  compression-corrected reference state (delta_ref = delta0/s(y)) was used
  so that the initial pressure equals the analytic hydrostatic profile
  (verified: p matches rho_l g (Ly-y) to <0.1 Pa at sampled particles).

## 3. Computed results

The simulation is **numerically unstable** before any terminal velocity can
be measured. Measured on the reduced domain (0.01 x 0.02 m, R/dx = 10,
N = 20 000, c0 = 30 m/s, dt at the acoustic limit ~9.7e-7 s):

| step | t (s) | max_speed (m/s) | u_y,gas mean (m/s) | ST on/off |
|---|---|---|---|---|
| 20 | 2.5e-5 | 7.2 | -0.075 | off |
| 60 | 5.3e-5 | 33.3 | -0.69 | off |
| 100 | 7.2e-5 | 34.4 | -0.15 | off |
| 160 | 1.1e-4 | 37.5 | -0.83 | on |
| 200 | 1.2e-4 | 175 | -3.7 | on |

max_speed exceeds the sound speed (30 m/s) by a factor of 2-6 within the
first 1.2e-4 s, i.e. the Mach number leaves the WCSPH validity range
(Mach < 0.3) almost immediately. The gas-phase mean velocity oscillates
between -1.5 and +0.6 m/s and never settles to a terminal value. No
terminal-velocity measurement is possible; `got` is null in verdict.json.

Diagnostic: the SPH pressure gradient of the (correct) linear hydrostatic
field reads (2680, 36) Pa/m at a bottom-row liquid particle instead of the
analytic (0, 9810) Pa/m — the discrete hydrostatic balance is not achieved
with the current kernel/reference-state combination at this resolution, so
the initial "equilibrium" radiates an acoustic transient that the weak
compressibility cannot absorb.

## 4. Figures

No field plots or comparison curves are produced: the run diverges before
any physically meaningful state exists, and plotting diverged fields would
be misleading. (Reason stated per report protocol: pure-failure run, no
valid field data.)

## 5. Caveats, limitations, friction

* **Reference value** is arithmetically inconsistent with its own formula
  (0.181 vs 0.128 m/s) and differs by a factor of ~3 from the in-repo
  Mendelson closure (0.407 m/s). Any future PASS/FAIL against 0.128 m/s is
  only as good as the re-verification against Zaidi & Jones (1995) Fig. 3.
* **Compute estimate in the spec is wrong**: "~15 min CPU, ~5000 steps"
  cannot cover t_end = 5 s at the acoustic dt (~1e-6 s) for any resolution
  that resolves a 1 mm bubble; 5 s would need ~5e6 steps.
* **Ecosystem friction (recorded honestly)**:
  1. `tensorsph.csf_consistent.mls_divergence` uses `torch.linalg.inv` on a
     batched (N,2,2) tensor: >100 s per call at 8e4 particles vs 0.01 s for
     the hand-inverted equivalent. This makes any time-dependent two-phase
     CSF run in the library impractical on CPU. (A verified fast
     replacement exists in this benchmark's run.py and could be promoted to
     the library.)
  2. The two-phase integrator has no compressed-lattice hydrostatic
     initialisation for a bounded box (the RT case builds one for a periodic
     column); a bubble-in-box case needs the same treatment to start in
     discrete equilibrium.
  3. The spec domain (0.1 x 0.5 m) at R/dx = 10/20 is 5e6/2e7 particles —
     outside what this CPU node can run; the spec should either shrink the
     domain or move the case to the GPU/cluster tier.

## 6. Error judgement

| quantity | ref | got | rel_error | < 3%? |
|---|---|---|---|---|
| U_terminal (m/s) | 0.128 | n/a (diverged) | n/a | **no — not measurable** |

Explicit answer: the key quantity cannot be compared because the simulation
diverges; the error is not <3% (it is undefined/infinite). This is an
honest FAIL at the solver-stability stage, not a tolerance failure.

**Verdict: FAIL.** Failure stage: time integration (acoustic instability
within 1.2e-4 s at R/dx = 10, reduced domain). Next steps (not done in this
mission, per scope "修求解器不是本单的事"): (a) compressed-lattice
hydrostatic initialisation for the bounded box; (b) re-verify the reference
value; (c) re-run at R/dx >= 20 on the cluster tier.
