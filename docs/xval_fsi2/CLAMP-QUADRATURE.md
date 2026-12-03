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
