# ADNUM C16 — matched rod-energy and two-way periodic pressure/rod coupling derivatives

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base main 531f4f5ca92688f1d99b617b453229591b209319; C17 merged as 55adf778e3caad0222a2eb991e3bf614b0a5d842. Classical numerical methods, no model training.

## Formulation, integration and scope

Existing fsi_elastic_gate uses an energy-based rod and interpolation to dynamic boundary particles. This opt-in module adds a hand-derived rod force and directional tangent matching the existing stretch/bend energy, plus a deliberately separate **conservative periodic pressure/rod reference** for studying two-way coupling derivatives. It does not change or claim to reproduce the Antoci dam-break/Adami wall model, which uses different boundary pressure and transfer physics.

For segment s=x_(k+1)-x_k, r=|s|, energy has stretch term EA/(2l0)*(r-l0)^2 and bending term EI/(2l0)*theta^2 using the existing signed atan2 angles and clamped-base angle. The derivative of the segment angle from vertical is a=(s_y,-s_x)/r²; differentiate its gradient and the stretch gradient analytically to obtain a force-JVP. Segment contributions scatter with opposite signs to their two nodes. AD uses jvp of the negative gradient of the actual rod_energy; FD differentiates the same analytic force by scaled central differences. Reject collapsed segments and relative-angle branch cuts. No smoothing or new material law.

Let q=[x_fluid;x_rod], B=diag(I,W) map the rod nodes to pressure sample positions, using the existing interpolation_matrix. The combined pressure cloud uses the C17 PeriodicPressure operator, including fixed Wendland support, density summation and hard Tait law. The joint force is B^T diag(m_cloud) a(Bq) plus the elastic rod force. This is the negative gradient of the joint discrete barotropic and rod energy. Cloud sample masses are pressure quadrature weights, not additional structural inertia; the rod uses rod_nodal_mass. The map is fixed and linear; its transpose is the work-conjugate force transfer. The coupled tangent action is B^T diag(m_cloud) J_a B d plus the rod action. Both off-diagonal fluid/rod blocks are nonzero and reciprocal for the unmasked force tangent in the smooth measured states. Analytic, FD and AD actions compose the same mapping and pressure/rod equations. The forward forces in every trajectory use the matched analytic force; AD changes the derivative backend, not the time integrator or forward force. FD differentiates each force component before the linear pullback and is not AD. Remove translations in the FD rod action using exact translational invariance.

The base rod node is fixed. Free-position residual R(y)=y-q-dt*v-(dt²/2)*M^-1 F((q+y)/2); the midpoint correction uses matrix-free GMRES, no preconditioner, rtol 1e-9 and atol 1e-14, and recomputed unpreconditioned linear residual for the supplied action. Newton absolute residual tolerance 1e-11, max 20 corrections with backtracking; failures do not mutate inputs. All-pair cloud cap 256 inherited from C17; no scalable neighbor search. CPU FP64; no viscous dissipation, free surface, gravity or physical impermeability qualification. Verification-scale parameters are synthetic, not an Antoci material fit.

## Reproduction and provenance

```sh
python -m pip install -e '.[test,implicit]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_fsi_gate_linearization.py
python -m examples.adnum_c16 --output c16_evidence.json
python -m examples.adnum_c16_diagnostics
python -m examples.adnum_c16_memory
base64 -d docs/research/adnum_c16_cpu_summary.json.gz.b64 | gzip -d > c16_summary.json
```

Local isolated source replay, not full checkout (container DNS could not resolve github.com). AMD EPYC 9V74, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP64, one thread. Reused prior C17 isolated kernel/pressure excerpts and exact C17 implicit_pressure.py (blob cee57fc578f254e69c76acd0a2fc6df094ac0d42). The local reduced ElasticGateCase includes only the material members needed by the experiment; original interpolation_matrix, rod_nodal_mass, rod_energy function text verified against fixed base by length/FNV-1a32: 578/726ad5e4, 243/93bcb5a5, 1562/fe3151b0. All five new source/test/benchmark/diagnostic/probe Git blobs match local executed files. No full package import or existing full Antoci test suite claimed. Final 12 targeted tests passed, 18 upstream Torch JIT deprecation warnings. An attempted streaming execution tool call was unsupported, but the normal synchronous benchmark succeeded; no incomplete samples used.

Original full evidence JSON SHA256 e09b8bca419b258172e73e927b53f399316ab7bedf1e6dbb50e6007565e5e9b8; diagnostics SHA256 e8003426dc6c669df15b6da6268da5b9cf6251bc4a8e568554762ff6a165fb83; memory SHA256 859fb336dd3d369f921900aa13c212af7487d6ef2671fa66c314f08901a90035. Compact checked-in decoded summary SHA256 1277b88e841c555d073d8276bd7feed9226185c096dca07d6416a3c8131cacee. All timing samples, per-trajectory diagnostics, block comparisons, beam anchors and memory records retained; full state arrays and Newton histories in local reproduction archive.

## Measured derivative and physical/numerical invariants

126 timed actions (63 isolated rod and 63 coupled; one warmup and seven measured per configuration). Rod JVP analytic/AD maximum relative difference 3.685e-16; FD 8.320e-10. Coupled full JVP maximum AD/analytic 3.212e-16, FD 4.790e-10. Separate input/output field block audit (24 rows) avoids large rod stiffness masking a smaller coupling block: maximum AD/analytic 5.604e-16, FD/analytic 2.228e-9. Test virtual-work identity, total force conservation, cross-block reciprocity and independent FD directional derivative of total potential. Test no-AD mode with both rod and pressure transforms disabled, and fail-closed solve.

|Rod nodes|Analytic JVP ms|FD ms|AD ms|
|---:|---:|---:|---:|
|9|0.268507|0.413583|4.605217|
|33|0.263330|0.527431|4.798573|
|129|0.280946|0.465379|4.416927|

|Fluid particles / rod nodes|Analytic coupled JVP ms|FD ms|AD ms|
|---:|---:|---:|---:|
|30/4|0.912340|1.289839|8.878070|
|56/5|1.143142|1.560670|9.108102|
|132/7|5.662151|3.527491|10.977519|

## Full coupled trajectories

Use n*n periodic lattice, replace final column with n interpolated rod samples, n=6,8,12; L=rho0=c0=1, h=1.3/n, gamma=7, calibrated density 1.08; synthetic rod E=50, thickness .1, rho=2, height (n-1)/n, n/2+1 nodes. Initial longitudinal fluid velocity .05 sin(2pi*x), rod at rest. t_end=.04, 8 fixed steps. DOP853 (rtol 1e-12, atol 1e-14) of the same coupled semidiscrete ODE is an independent time integrator, not independent continuum fluid validation. Changing n also changes rod geometry, so not a fixed-domain spatial convergence study.

45 timed complete trajectories all passed (three sizes, three backends, one warmup + five repeats). Time includes energy/reference and momentum checks. Maximum velocity relative error 1.36771e-5; maximum tip relative error .009692613; total barotropic+elastic+kinetic energy relative drift <=1.92906e-7; base reaction impulse-corrected momentum absolute defect <=4.079e-18; max final position residual 6.954e-15; matched final-state component difference <=1.111e-16. The total energy includes precompression; no perturbation-only energy claim. Minimum density 1.06887 remains above hard pressure threshold. The clamp is excluded from velocity update but its reaction is included in momentum balance.

|Fluid/rod|Analytic ms|FD ms|AD ms|Newton corrections|Krylov iterations|Tip relative error|
|---|---:|---:|---:|---:|---:|---:|
|30/4|72.203524|84.703936|321.625455|8|16|0.7551%|
|56/5|92.176087|109.369477|398.713519|8|20|0.9693%|
|132/7|204.652773|233.896260|557.294941|8|24|0.6721%|

AD full solve 4.45/4.33/2.72x analytic. No time advantage over FD or analytic; same nonlinear/Krylov counts. At fixed n=6, 8/16/32 steps to .04 give velocity relative errors 4.898416e-6/1.224775e-6/3.062044e-7, observed orders 1.99980 and 1.99995; tip relative error .755061%/.188790%/.047199%. Time refinement only.

## Independent cantilever linearization anchor

Unit-length straight rod, tip load 1e-6, m=n_nodes-1 segments. Independent discrete small-angle compliance is P*l0³/EI * sum(j², j=1..m), continuum EB is P*L³/(3EI). Solve the transverse tangent system with fixed base using analytic rod_action. At 9/33/129 nodes continuum relative errors .1953125/.04736328/.01174927 (19.53/4.74/1.17%). Max discrete relative error 4.752e-10. This is linearized static rod validation, not large-deformation or full FSI reference.

## Memory

Nine separate Linux RSS high-water probes, three small warmups then one target action; at 256 pressure samples (240 fluid+16 gate samples, nine rod nodes), analytic/FD/AD absolute peak 287.680/286.887/352.430 MiB, incremental RSS .777/0/4.965 MiB. One probe/configuration; zero increment means allocator reuse/high-water behavior, not zero working storage. AD overhead includes Torch transformation runtime. Not full-solver or GPU memory.

## Remaining gates

Full repository CI and independent replay; actual Adami/free-surface boundary formulation and its cross tangents, Antoci experimental reference, scalable neighbor search and 3-D, partitioned comparison with common residual, preconditioning, stronger load scenarios, full trajectory memory, GPU/SDAA remain open. No claim of general engineering validity, full Antoci reproduction, monolithic superiority or paper readiness. Current production defaults unchanged.
