# Root rotation quadrature for the FSI2 cantilever

A segment represents the tangent at its midpoint. The distance from the fixed support to the first midpoint is h/2, while successive midpoints are h apart. The opt-in `--half-cell-clamp` weights the first turning angle by 2EI/h. Interior angle stiffnesses remain EI/h. Automatic structural subcycling uses the energy Hessian for the selected clamp.

The dry beam has L = 0.35 m, thickness 0.02 m, unit width, Young’s modulus 56 kPa and density 10000 kg/m³. For a transverse unit tip load the continuum small-deflection compliance is L³/(3EI). In the discrete chain a virtual unit load gives moments proportional to the distance to the tip. Summing squared moments divided by each spring stiffness gives a compliance ratio of 1 + 1/(2N²) for half-cell integration and 1 + 3/(2N) + 1/(2N²) for full-cell integration (N segments). The production energy Hessian and this virtual-work solution agree to better than 1e-8 relative at every resolution.

The first three independent reference frequencies are β²√(EI/(ρA))/(2πL²), where cos(β)cosh(β) = −1. Relative errors below use (discrete/reference − 1) × 100.

| Segments | Root interval | Tip compliance (%) | First frequency (%) | Second (%) | Third (%) |
|---:|---|---:|---:|---:|---:|
| 8 | full | +19.53125 | -11.61482 | -13.72659 | -17.53609 |
| 8 | half | +0.78125 | -1.29924 | -6.22342 | -12.31299 |
| 16 | full | +9.57031 | -6.02351 | -6.62458 | -7.72845 |
| 16 | half | +0.19531 | -0.32907 | -1.64512 | -3.40700 |
| 32 | full | +4.73633 | -3.06776 | -3.22793 | -3.52351 |
| 32 | half | +0.04883 | -0.08254 | -0.41736 | -0.87604 |
| 64 | full | +2.35596 | -1.54812 | -1.58944 | -1.66581 |
| 64 | half | +0.01221 | -0.02065 | -0.10473 | -0.22060 |

Time-domain control at N = 16 uses tip displacement 0.0001 L, zero fluid load and the production symplectic Euler update. The full- and half-cell frequencies measured by tip up-crossings are 0.0586526 and 0.0622066 Hz respectively. These are dry structural measurements. A loaded FSI2 oscillation also depends on the fluid forces and coupling.

## Reproduction

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_clamp_quadrature.py
python -m pytest -q tests/test_fsi2_modal_reference.py
```

[Eight static/modal cases and two free-decay records](assets/clamp_quadrature.json) · [Structural time-step reference](ROD-SUBSTEP-SPECTRUM.md)

## Static equilibrium under a finite transverse tip load

Use the same 0.35 m dry beam and a fixed-direction vertical force P at the tip. The load parameter is PL²/EI. The static solver eliminates segment lengths using axial equilibrium, so a segment tilted by θ has length h(1 + P sinθ/EA). The remaining rotational equations use the clamp and interior spring energies of the time-domain rod. At the returned nodes, the actual Cartesian nodal forces (autograd of the production energy plus applied load) agree with equilibrium to within 1.5 × 10⁻⁹ of P for all 32 runs.

For the independent extensible elastica, use undeformed arclength divided by L, fix the base angle and impose zero tip bending moment. The continuum equation is θ″ = −(PL²/EI)(1 + P sinθ/EA)cosθ. Integrate both coordinates using the local stretch and solve the two-point boundary-value problem. At zero axial strain this reproduces the separately implemented inextensible shooting solution. Displacements below are taken relative to the root. The x coordinate measures the horizontal projection along the undeformed rod.

| PL²/EI | Reference tip y/L | 16-segment full-cell tip y/L | 16-segment half-cell tip y/L | Full / half transverse error (%) |
|---:|---:|---:|---:|---:|
| 0.1 | 0.033295 | 0.036476 | 0.033360 | +9.554 / +0.195 |
| 1 | 0.301774 | 0.326911 | 0.302327 | +8.330 / +0.183 |
| 3 | 0.603732 | 0.637470 | 0.604742 | +5.588 / +0.167 |
| 10 | 0.812784 | 0.843192 | 0.814541 | +3.741 / +0.216 |

The half-cell result captures the large transverse displacement and horizontal shortening on the primary static branch. The [32 equilibrium records](assets/nonlinear_cantilever_tip.json) include both tip coordinates, last-segment midpoint angle, continuum tip angle and Cartesian force residual. The fluid-loaded oscillation is measured in a separate time-domain experiment.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_nonlinear_tip_equilibrium.py --check-archive
python -m pytest -q tests/test_fsi2_nonlinear_tip.py
```

## Fluid-loaded beam on the 30–50 D/U window

Use the reflected-outlet FSI2 case with dx = 0.02 m, mean inlet speed 0.2 m/s and the similarity-scaled 10 s ramp. The dry-rod comparison above uses the same bending law. The coupled calculation has 17 structural segments, a 1.04 ms fluid step, two structural substeps and Aitken coupling with at most six iterations. Compare startup-to-end trajectories of 24,038 accepted steps. Both supply 9,615 samples on the requested 15–25 s window. The published x and y tip half-range amplitudes are 12.44 and 80.60 mm. The table gives raw half-range amplitudes; the independent gate also checks stationarity and cycle coverage.

| Root interval | x amplitude (mm) | y amplitude (mm) | Late/early y half-range | Vertical frequency (Hz) | Gate |
|---|---:|---:|---:|---:|---|
| Full | 23.0216 | 78.1957 | 0.6559 | 0.33846 | withheld |
| Half | 19.1686 | 71.8332 | 2.0855 | 0.58395 | withheld |

Recorded gate outcomes: full cell — tip window lacks a stationary oscillation in the VIV band. half cell — tip window lacks a stationary oscillation in the VIV band. The [recomputed statistics](assets/reflected-clamp-window-comparison.json) retain particle counts, coupling residuals, tip means and centreline frequency diagnostics. [Half-cell metadata](assets/reflected-half-clamp-dx002-25s.json) · [Half-cell trajectory](assets/reflected-half-clamp-dx002-25s.npz) · [Full-cell trajectory](assets/reflected-outlet-dx002-25s.npz)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/compare_clamp_windows.py docs/xval_fsi2/assets
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --reflected-outlet --beam-modes --half-cell-clamp --tag reflected-half-clamp-dx002 --out-dir /tmp/fsi2-clamp
python benchmarks/xval_fsi2/audit_canonical_window.py /tmp/fsi2-clamp/similarity_corrected_reflected-half-clamp-dx002.json /tmp/fsi2-clamp/similarity_corrected_reflected-half-clamp-dx002.npz
```

## Continuation from 25 to 35 s with matched root quadratures

Retain the startup-to-25 s trajectories from the preceding section, then continue each calculation to 35 s. For both root rules compare every archived array up to the restart sample exactly. Verify the full accepted clock, material groups, solver settings, particle balance and structural substeps before comparing the next 50–70 D/U interval. This interval tests whether the suppressed response persists after the standard assessment window. The Turek–Hron reference half-amplitudes remain 12.44 and 80.60 mm.

| Root rule | Early y half-amplitude (mm) | Later x / y half-amplitudes (mm) | Later y amplitude ratio (second/first half) | Measured cycles | Later gate |
|---|---:|---:|---:|---:|---|
| full_cell | 78.196 | 15.170 / 59.154 | 0.8979876718682337 | 2.8624590651979758 | withheld |
| half_cell | 71.833 | 9.027 / 44.259 | 1.080849854060341 | 3.038874841972187 | scored |

Assessment details: full_cell — fewer than three measured cycles in the window. half_cell — scored.

[Matched 25–35 s statistics](assets/reflected-clamp-later-comparison.json) · [Half-cell continuation metadata](assets/reflected-half-clamp-dx002-35s.json) · [Half-cell history](assets/reflected-half-clamp-dx002-35s.npz) · [Full-cell history](assets/reflected-outlet-dx002-35s.npz)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/compare_clamp_windows.py docs/xval_fsi2/assets --late-window
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 35 --t-measure-start 25 --solver aitken --max-iter 6 --reflected-outlet --beam-modes --half-cell-clamp --tag reflected-half-clamp-dx002-35s --out-dir /tmp/fsi2-later
```

## Third matched window at 35–45 s

Retain both uninterrupted histories from rest. Verify the 35 s prefix of each raw trajectory array bit for bit, then verify matching accepted times and structural substeps across root rules. The full-cell archive originally measured 25–45 s. Recompute that amplitude from its original trajectory before taking the narrower slice. The half-cell run restarts at step 33654. For this similarity scaling 35–45 s corresponds to 70–90 D/U. The independent Turek–Hron reference half-amplitudes are 12.44 mm streamwise and 80.60 mm transverse. Each window uses the existing stationarity, frequency-band, cycle-count and wall-containment checks.

| Time window (s) | Root | x / y half-amplitude (mm) | Measured cycles | Window status | Signed transverse error if scored (%) |
|---|---|---:|---:|---|---:|
| 15–25 | full_cell | 23.022 / 78.196 | 3.239 | withheld | withheld |
| 15–25 | half_cell | 19.169 / 71.833 | 3.166 | withheld | withheld |
| 25–35 | full_cell | 15.170 / 59.154 | 2.862 | withheld | withheld |
| 25–35 | half_cell | 9.027 / 44.259 | 3.039 | scored | -45.09 |
| 35–45 | full_cell | 17.397 / 60.329 | 3.137 | scored | -25.15 |
| 35–45 | half_cell | 20.106 / 64.236 | 3.274 | scored | -20.30 |

The full-cell third window contains 9616 samples. Its eligibility result is scored.

The half-cell third window contains 9616 samples. Its eligibility result is scored.

[Third-window statistics](assets/reflected-clamp-third-comparison.json) · [Half-cell metadata](assets/reflected-half-clamp-dx002-45s.json) · [Half-cell trajectory](assets/reflected-half-clamp-dx002-45s.npz) · [Full-cell trajectory](assets/reflected-outlet-dx002-45s.npz)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/compare_clamp_windows.py docs/xval_fsi2/assets --window-end 45
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --reflected-outlet --beam-modes --half-cell-clamp --tag reflected-half-clamp-dx002-45s --out-dir /tmp/fsi2-third
```

## Whole-body force and interface work in the third window

Retain the accepted trajectories, root models and physical settings above. Compare pressure-fit and viscous load on the entire cylinder–beam body on the same 9616 samples from 35.00016 to 44.99976 s. Sum the two loads at each time, then divide by ½ρU²D = 2 N/m and take the mean and half range. The published table's force scale is 50 N/m. In both similarity systems its dimensionless references are 4.1766 for mean drag, 1.475 for drag half range and 4.684 for lift half range. Sum work only on the 9615 complete intervals between the first and last displacement samples.

| Clamp | Mean drag coefficient | Drag half range | Lift half range | Sum of absolute structural minus wall-work increments (J/m) |
|---|---:|---:|---:|---:|
| Full cell | 3.86103 | 76.7835 | 126.924 | 2.40241 |
| Half cell | 4.37959 | 81.8746 | 137.751 | 2.19404 |

Mean drag is within 15% for both clamps. Both force half ranges exceed that tolerance by large margins. At the half-cell maximum lift, the pressure coefficient is 151.580 and the viscous coefficient 0.1131. At minimum lift, they are −123.957 and +0.1482. This locates the excessive extrema in the sampled pressure load. The data do not isolate a specific pressure reconstruction error. The archive exposes each extremum time, signed coefficient error, work transfer identity and original independent table digest.

[Unfiltered whole-body loads and work](assets/reflected-clamp-third-force-work.json) · [Independent material and reference scales](FSI2_REFERENCE_CORRECTION.md)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/compare_clamp_force_work.py docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/reflected-clamp-third-force-work.json
```
