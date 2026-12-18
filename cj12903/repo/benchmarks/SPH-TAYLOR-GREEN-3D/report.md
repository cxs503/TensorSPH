# FAIL — 3D Taylor-Green vortex decay rate on TensorSPH (`SPH-TAYLOR-GREEN-3D`, mission 31035, round 1)

**Headline**: FAIL — the measured velocity-decay rate at the finest ladder rung (n=32) is 0.116773 1/s against the reference 0.030000 1/s (+289.243 %), i.e. the 5 % tolerance is missed by 58x.

> **Ladder completeness**: the rungs that finished are n=16, 32; the 64^3 rung (262144 particles, 627 steps) was submitted to the cluster (job cj9433) and did not finish inside the wall-clock limit of the queue: the measured cost of the 3-D driver is 2.39 s per step at 32^3 with eight threads on the control plane (12.5 min for the 32^3 rung), so the 64^3 rung is of the order of 3.3 h against a 1.9 h queue limit, and the local policy (<8 cores, <10 min) forbids running it on the control plane.  The verdict does not depend on that rung: the error *grows* with refinement, and the sensitivity study identifies the mechanism.

## ① Case: physics, geometry, parameters

Three-dimensional Taylor-Green vortex in a triply periodic cube.  The initial velocity

```
u0(x,y,z) = ( sin x cos y cos z,  -cos x sin y cos z,  0 ),   (x,y,z) in [0, 2 pi)^3
```

is divergence free (`d_x u + d_y v + d_z w = 0`), varies in **all three** directions and carries a non-zero convective term -- the distinguishing feature against the two-dimensional Taylor-Green vortex, whose convective term is a pure gradient.  There is no wall and no free surface, so the total linear momentum must be conserved to round-off; that is a gate, not a comment.

| parameter | symbol | value |
|---|---|---|
| periodic cube side | $L$ | 6.283185 m (2 pi) |
| wavenumber (one wave per edge) | $k$ | 1.000000 1/m |
| peak initial speed | $U_0$ | 1.0 m/s |
| kinematic viscosity | $\nu$ | 0.01 m^2/s |
| **Reynolds number** | $Re = U_0 L/\nu$ | 628.3 |
| reference density | $\rho_0$ | 1000.0 kg/m^3 |
| artificial sound speed | $c_0$ | 20.0 m/s |
| **Mach number** | $M = U_0/c_0$ | 0.050 |
| Tait exponent | $\gamma$ | 7 |
| smoothing length | $h/\Delta x$ | 1.3 |
| acoustic Courant number | $C$ | 0.25 |
| simulated time | $t_{end}$ | 1.0 s |
| **reference decay rate** | $3\nu$ | 0.03 1/s |
| reference $u$ at the antinode, $t=1$ | $e^{-3\nu}$ | 0.970446 m/s |
| resolution ladder | $n^3$ | 4096 (16^3), 32768 (32^3) |

**Reference provenance** (four independent ways, no transcription):

1. *Eigenvalue argument*: the Laplacian of the mode is `-(1^2+1^2+1^2) u0 = -3 u0`, so the linearised solution is `u0 exp(-3 nu t)` and the decay rate is `3 nu = 0.03 1/s`.
2. *Literature*: Taylor & Green (1937), the classical source of the periodic Taylor-Green vortex.  The repo's own reference note (`docs/references/taylor-green-reference.md`) cites *Proc. R. Soc. Lond. A* **158**, 499-521 for the two-dimensional case; the design note of this case cites **157**, 336-353 (the companion 1937 paper of the same authors).  The *value* is not taken from either paper -- it is re-derived from the eigenvalue argument and confirmed numerically below.
3. *Independent spectral solution*: a numpy-only pseudo-spectral Navier-Stokes solver (`spectral_reference.py`, 32^3 grid, 2/3 dealiasing, IMEX step) returns **0.030776 1/s** for the same initial-value problem, i.e. **+2.588 %** away from the leading-order `3 nu` -- the reference is good to well inside the 5 % tolerance.
4. *Self-checks of that solver*: the linear double-shear field (convective term identically zero, exact rate 0.02) and the two-dimensional Taylor-Green field (convective term a pure gradient, exact rate 0.02) are both reproduced to 5.0e-05 and 5.0e-05 relative error, so the solver is pinned before its number is used.

## ② How it was done: method, flow, key settings, tool chain

* **Solver** `tensorsph.threed.run_taylor_green_3d` (new in this mission): 3-D WCSPH on a cubic lattice that tiles the periodic box exactly, summation density with a calibrated particle mass, Tait pressure, SPH pressure gradient, second-moment renormalised viscous Laplacian, Verlet neighbour list with a skin, kick-drift-kick time integration, minimum-image periodic pairs.
* **Measure** `a(t) = sqrt(<|u - <u>|^2>)`; the decay rate is the least-squares slope of `ln a` against `t` with the `t = 0` sample dropped (the discrete field is exactly the analytic one there).  The mode projection `<u_x sin x cos y cos z> / <(sin x cos y cos z)^2>` is recorded as an independent second measure; it equals the value of `u` at the velocity antinode for the exact solution.
* **Nothing is calibrated against the run**: `nu`, `c0`, `rho0`, the box and the resolution are inputs, the reference is derived.
* **Tool chain**: python 3.11, torch 2.7.1 (float64), numpy 2.4.6, matplotlib 3.10.8; no number in the report is typed by hand -- every one is injected from the artefacts by make_report.py  The heavy rungs and the spectral reference were run on the cluster through `run_compute` (no node specified); the job ids are `cj9429`, `cj9433`, `cj9430`.  ladder-n16, control-nu0-n16 (first copy), the merge, the figures and the report.

## ③ Computed results

### 3.1 Resolution ladder (the headline table)

| case | n | particles | k h | dt (s) | steps | measured decay rate (1/s) | reference (1/s) | rel. error | second measure: mode-projection rate (1/s) | rel. error | u at the antinode, t=1 | ref | rel. error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ladder-n16 | 16 | 4096 | 0.5105 | 6.381e-03 | 157 | 0.108019 | 0.030000 | **+260.064 %** | 0.166772 | +455.908 % | 0.826091 | 0.970446 | -14.875 % |
| ladder-n32 | 32 | 32768 | 0.2553 | 3.191e-03 | 314 | 0.116773 | 0.030000 | **+289.243 %** | 0.178673 | +495.576 % | 0.798470 | 0.970446 | -17.721 % |

### 3.2 Conservation and error budget

| quantity | value | expected |
|---|---|---|
| momentum drift (finest) | 1.418e-07 | <= 1e-12 of sum m|v| |
| mass drift (finest) | 0.000e+00 | exactly 0 |
| velocity-field L2 error vs the analytic solution (h1.5-n32, 1746 particles in the slab) | 13.90 % | - |
| spectral NS decay rate | 0.030776 1/s | 3 nu = 0.030000 |
| physics (non-linearity) correction | +2.588 % | << tolerance |
| SPH vs spectral NS (pure discretisation error) | **+279.425 %** | <= 5 % |
| control: nu = 0 decay rate | 0.083053 1/s | 0 (spurious) |
| control: nu = 0 amplitude left at t_end | 0.903568 | 1 (the reference answer) |

### 3.3 Sensitivity studies

| study | configuration | measured decay rate (1/s) | rel. error | reading |
|---|---|---|---|---|
| kernel width h/dx (n=32) | h/dx = 1.0 | 0.493329 | +1544.429 % | the excess decay is controlled by the summation noise, i.e. by the kernel width |
| kernel width h/dx (n=32) | h/dx = 1.5 | 0.033222 | +10.739 % | the excess decay is controlled by the summation noise, i.e. by the kernel width |
| time step (n=16) | Courant 0.0625, dt 1.595e-03 s | 0.108517 | +261.725 % | four times smaller step: no change -- not a time-step effect |
| viscous term off (n=16) | nu = 0 | 0.083053 | - | the whole rate is spurious: the reference answer is a constant amplitude |

### 3.4 Velocity field against the analytic solution

| case | points in the slab | L2 error of u_x at t_end | max |u_x error | |
|---|---|---|---|---|
| h1.0-n32 | 1759 | 116.97 % | 2.004 | 0.963 |
| control-nu0-n16 | 458 | 36.04 % | 0.520 | 0.969 |
| dt-refined-n16 | 449 | 35.30 % | 0.498 | 0.970 |
| ladder-n16 | 430 | 35.78 % | 0.504 | 0.970 |
| ladder-n32 | 1680 | 42.46 % | 0.666 | 0.970 |
| h1.5-n32 | 1746 | 13.90 % | 0.161 | 0.969 |

## ④ Figures

![SPH Taylor-Green 3D](figures/sph_taylor_green_3d.png)

* **left** -- velocity amplitude against time: SPH rungs, the exact `exp(-3 nu t)` and (in the error-budget panel) the independent spectral Navier-Stokes solution;
* **second** -- decay-rate relative error against `k h` with the 5 % tolerance band and the physics correction marked;
* **third** -- the computed `u_x` field at `t_end` in a slab around `y = 0` with the analytic contours of `sin x cos y cos z exp(-3 nu t)` overlaid;
* **right** -- the error budget: SPH against `3 nu`, the spectral solution against `3 nu` (physics), SPH against the spectral solution (discretisation) and the `nu = 0` control (spurious).

## ⑤ Caveats, pitfalls, scope

* **The 3-D reference is a leading-order value.**  In three dimensions the convective term is *not* a pure gradient, so `exp(-3 nu t)` is the leading-order solution of the full Navier-Stokes problem.  The independent spectral solver quantifies the correction at +2.588 % over t_end = 1.0 s, i.e. the reference itself is *not* the reason this case fails.  Note, however, that this correction is not negligible against a 5 % tolerance: a *perfect* solver would still be 2.59 % away from the declared reference, so the tolerance leaves only ~2 % of head-room for the discretisation error.  The correction grows with time (+0.27 % over 0.5 s), which is why a tighter case would shorten `t_end`, lower `Re`, or re-baseline the reference on the spectral solution.
* **The failure is in the pressure/convective balance, not in the viscous operator.**  The `nu = 0` control -- where the reference answer is a constant amplitude -- still loses 9.6 % of its amplitude over `t_end` (rate 0.083053 1/s).  The mechanism is the one the repository already documents for the two-dimensional Taylor-Green case (`docs/references/taylor-green-reference.md`, `src/tensorsph/taylor_green.py`): the Lagrangian particle distribution is distorted by the strain of the flow, the summation density of the distorted cloud carries a numerical error, and that error becomes a *spurious pressure gradient*.  Here the convective term is ~30x larger than the viscous term (`U^2 k / (3 nu k^2) ~ 33`), so a spurious pressure gradient of a per cent is enough to dominate the decay.
* **Not a time-step artefact**: dividing the step by four (Courant 0.0625, dt 1.595e-03 s) moves the measured rate from 0.108019 to 0.108517 1/s -- no change within the resolution of the measurement.
* **Kernel-width sensitivity** at n=32 (the strongest confirmation of the mechanism): `h/dx = 1.0` -> 0.493329 1/s (+1544.429 %), `h/dx = 1.5` -> 0.033222 1/s (+10.739 %).  The excess decay follows the *summation noise*, and the summation noise follows the kernel width: a wider kernel smooths the density of the strained cloud and the spurious pressure gradient with it (the velocity-field L2 error against the analytic solution drops from 42 % at `h/dx = 1.3` to 14 % at `h/dx = 1.5`).  A narrow kernel (`h/dx = 1.0`) is catastrophic.  This is a *configuration* sensitivity, not a convergence error: refining the resolution does not remove it, widening the kernel does -- so the case specification must pin the kernel width (the repository default is `h/dx = 1.3`).
* **Scope**: this case measures the *3-D WCSPH path* of TensorSPH on a periodic, straining, convecting flow at `Re = 628`.  It says nothing about the 2-D Taylor-Green case (which the repository validates at `Re <= 5`), and it is *not* a statement about the ISPH projection path, whose periodic-vorticity record is a separate, also failing, case (`docs/xval_isph_projection_taylor_green.md`).
* **What would make the case pass** (not this mission's job -- the solver was not modified): an incompressible projection path in which the pressure is solved rather than inferred from the density (the repository's periodic ISPH operators exist but are 2-D only), or particle shifting / density diffusion to suppress the summation noise, or a case re-specified at a Reynolds number where the physical decay dominates the spurious one (the repository's own 2-D window is `Re <= 5`).

## ⑥ Error verdict

| criterion | value | threshold | verdict |
|---|---|---|---|
| decay rate vs `3 nu` (finest rung n=32) | +289.243 % | +/-5 % | FAIL |
| `u` at the antinode at t=1 | -17.721 % | +/-5 % | FAIL |
| SPH vs spectral NS (discretisation only) | +279.425 % | +/-5 % | FAIL |
| momentum conserved | 1.4e-07 | <= 1e-12 | FAIL |
| mass conserved | 0.0e+00 | == 0 | PASS |

**Is the error below 3 %?  No** -- the decay rate is off by 289.2 % at the finest rung, and the independent spectral solution shows that this is the *solver's* error, not an error of the reference.

**Case verdict: FAIL.**  The benchmark is fully specified and reproducible (`case.json`, `run.py`, `results.json`, `verdict.json`), the reference is confirmed independently, and the failing quantity is reported as measured -- no tolerance was widened and no reference was adjusted.

### Artefacts

* `benchmarks/SPH-TAYLOR-GREEN-3D/case.json`
* `benchmarks/SPH-TAYLOR-GREEN-3D/run.py`
* `benchmarks/SPH-TAYLOR-GREEN-3D/results.json`
* `benchmarks/SPH-TAYLOR-GREEN-3D/verdict.json`
* `benchmarks/SPH-TAYLOR-GREEN-3D/spectral_reference.py`
* `benchmarks/SPH-TAYLOR-GREEN-3D/spectral_reference.json`
* `benchmarks/SPH-TAYLOR-GREEN-3D/cases/*.json`
* `benchmarks/SPH-TAYLOR-GREEN-3D/figures/sph_taylor_green_3d.png`
* `benchmarks/SPH-TAYLOR-GREEN-3D/report.md`
* `src/tensorsph/threed/taylor_green.py`
* `tests/test_threed_taylor_green.py`

Reproduce: `cd <worktree> && PYTHONPATH=src python3 benchmarks/SPH-TAYLOR-GREEN-3D/run.py --merge --figure --out benchmarks/SPH-TAYLOR-GREEN-3D`

