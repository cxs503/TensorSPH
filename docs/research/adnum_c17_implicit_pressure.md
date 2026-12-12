# ADNUM C17 — periodic SPH pressure implicit midpoint and matched derivative actions

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base main 9ffa192d54deccc0697b6217fedf4d34093ddee9. Classical numerical methods only; no model training.

## Reusable asset and exact scope

The opt-in module tensorsph.wcsph.implicit_pressure provides PeriodicPressure.force, action, energy and step. Reuse existing Wendland C2 kernel_pairs/self_contribution and hard Tait pressure via the existing tait_pressure function. Two-dimensional periodic square, fixed h and masses, inviscid, no gravity or walls. Sum all unordered pairs with minimum-image separation and compact support 2h < L/2, so changing support membership does not silently drop neighbors. Reject coincident particles. All-pair enumeration is O(N²), limited to 256 particles; matrix-free refers to absence of a global assembled acceleration Jacobian, not linear-cost neighbor search. The original explicit WCSPH solver/default is unchanged. CPU FP64 only.

For each pair, rho_i=m_i W(0)+sum m_j W_ij, p_i=Tait(rho_i), Q_i=p_i/rho_i², a_i=-sum m_j(Q_i+Q_j) grad W_ij. The analytic JVP differentiates density, pressure and Q as well as the kernel gradient, including the derivative of the pair direction. AD uses torch.func.jvp of the same acceleration function; FD uses scaled central differences, with the uniform-translation component removed exactly before perturbing. At the hard pressure threshold the analytic and AD paths choose the active one-sided derivative; this is not a unique classical derivative. Neither smoothing nor physical-law changes are introduced.

Eliminate velocity in the implicit midpoint equations: R(y)=y-x-dt*v-(dt²/2)*a((x+y)/2). J_R v=v-(dt²/4)*J_a v. GMRES, no preconditioner, rtol 1e-9 and atol 1e-14, followed by independent unpreconditioned residual check for the supplied action. Newton absolute position residual tolerance 1e-11, backtracking, at most 15 corrections. Failure raises without mutating the input. The velocity update uses midpoint acceleration, not cancellation-prone subtraction. No global dense Jacobian is needed. SciPy >=1.12 is an optional implicit dependency, also included in test extra.

## Reproduction and provenance

```sh
python -m pip install -e '.[test,implicit]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_implicit_pressure.py
python -m examples.adnum_c17 --n 6 8 12 --output c17_evidence.json
python -m examples.adnum_c17_memory
```

AMD EPYC 9V74, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP64, one thread. Local isolated replay, not full checkout CI (container cannot resolve github.com). Replayed original production Wendland and pressure function excerpts; the unused alternate kernel branches are not included in this reduced local package. Verified original function source fingerprints for normalisation, _wendland_shape, shape, kernel_value, self_contribution, pressure_cut; whitespace-normalized tait_pressure matches; kernel_pairs executable code matches, with a docstring-only wording difference in initial replay corrected afterward. No claim of full production force/neighbor/solver parity. New source, tests, benchmark and memory-probe file blobs verified against local versions. Benchmark originally executed before semicolon-only lint formatting of the benchmark; tests rerun after formatting. No actual full-repo Ruff execution claimed.

[Compact measured evidence](adnum_c17_cpu_summary.json) retains all timing samples rounded to ns, diagnostics, FD failure and memory rows. Full original state arrays and every Newton history are in the local reproduction archive; original evidence SHA256 9d8c11846083348190e032bfc686ffdf3e09d2065dc4091161fc466bfeefbfb5, memory SHA256 d861381b40da0a47ebf58495791924fa65a8775b569c3edfdf504100addf0f90. Initial test run 7 passed, 1 failed: pure translation FD action maximum absolute 6.34108e-9 exceeds 1e-10 gate. Removing the mathematically null translation component fixed numerical cancellation without relaxing tolerance. Final 10 tests pass (18 Torch JIT deprecation warnings). Tests cover JVP agreement, mass-weighted symmetry, momentum tangent, translation nullspace, hard-cut branch, discrete acoustic mode, temporal order, no-AD path and failure without mutation.

## Cost and numerical accuracy

Square lattices 6x6,8x8,12x12; equal masses calibrated to density 1.08; nondimensional reference parameters L=rho0=c0=1, gamma=7, h=1.3/n. Random position perturbation 1e-4 times seeded Gaussian direction for action tests. One warmup, seven timed actions per configuration, 63 measurements. Maximum AD/analytic relative JVP difference 3.734e-16, FD/analytic 7.233e-10.

|Particles|Analytic JVP ms|FD JVP ms|AD-JVP ms|
|---:|---:|---:|---:|
|36|0.466150|0.668718|4.017586|
|64|0.728049|0.970247|4.554493|
|144|2.074177|2.713591|5.982658|

Nonlinear trajectory: initial velocity .01 sin(2pi x), zero transverse velocity, t_end=.04, 4 fixed steps. Independent DOP853 integration of the SAME semidiscrete ODE, rtol=1e-12, atol=1e-14, provides a temporal reference, not independent continuum validation. One warmup and five formal full runs/configuration: all 45 pass. Timing includes invariant checks. All paths use four Newton corrections and eight GMRES iterations. Max final state component difference across matched methods 6.223e-19; maximum final position residual 1.067e-14; momentum absolute error <=8.691e-19 and total barotropic energy relative drift <=4.437e-10 in the formal timed trajectories. Minimum density >1.0775, safely on active pressure branch. Energy gate refers to total energy including precompression energy, not perturbation energy alone.

|Particles|Analytic ms|FD ms|AD ms|Velocity relative error vs DOP853|
|---:|---:|---:|---:|---:|
|36|16.129843|19.160217|72.995237|1.797535e-5|
|64|25.504524|29.673170|82.104305|2.778779e-5|
|144|62.959320|80.250833|140.547811|3.798788e-5|

AD full solve cost 4.53,3.22,2.23 times analytic. AD remains slower than FD. No measured benefit over a matched explicit scheme or proof of larger stable dt. Full trajectory error at fixed dt increases with lattice frequency; do not interpret these three mesh sizes as a continuum spatial-convergence study.

## Independent discrete Fourier and temporal anchors

The uniform lattice linear acoustic symbol is derived by summing pair kernel gradient/Hessian and EOS derivatives against exp(-ik delta_x) in independent scalar NumPy formulas; for the longitudinal sine mode, omega=6.027285,6.709750,7.242837 on the three lattices, relative residual of the eigen-action <=2.916e-15. The symbol is an independent discrete mathematical check, not a continuum acoustic speed calibration. At hard pressure threshold the one-sided derivatives are 0 and c0²; AD chooses c0². Central FD crosses this kink and is not an unconditional reference.

Fixed 36-particle lattice, t_end=.08, analytic midpoint vs DOP853:
|Steps|Relative velocity error|
|---:|---:|
|4|3.052162e-4|
|8|7.646083e-5|
|16|1.912503e-5|

Observed orders 1.9970 and 1.9993, consistent with second-order time integration. This is time refinement at fixed particle discretization.

## Memory and limits

Nine independent Linux RSS high-water probes, three small warmups, input prepared before baseline, one target action per process. At 256 particles analytic/FD/AD peak RSS 287.83/285.89/351.18 MiB; high-water increments 1.855/0/5.500 MiB. A zero increase does not imply zero memory consumption. Not steady-state, full trajectory or accelerator memory.

Full repository CI, independent reproduction, scalable neighbor list with correct periodic candidate handling, preconditioning, 3-D, viscosity, free surface, moving boundaries, continuum resolution study, matched explicit stability/cost, GPU/SDAA and engineering qualification remain open. No paper-readiness claim, no lowered original gates.
