# Developed FSI2 restart with an affine beam traction

After 48,077 steps, restart the same 10 mm half-cell-clamp simulation at 25.00004 s. Both branches use fluid-side neighbours and identical inlet, outlet, coupling tolerance, relaxation and initial state. Compare the kernel mean with the wall intercept of a local affine pressure fit. A rank-deficient fit uses its weighted mean. For strong and loose coupling the fit includes the acoustic impedance correction when selected. The similarity driver exposes the option as `--affine-beam-pressure`; combine with `--fluid-side-beam-pressure` to reproduce the selection in this comparison.

Advance 120 steps to 25.06244 s. Add fitted pressure and viscous body lift and divide by 2 N/m to form the lift coefficient. The kernel-mean control reproduces every archived channel and summary of the [one-sided developed restart](DEVELOPED-BEAM-PRESSURE-SIDES.md). The [analytic thin-strip force and moment](AFFINE-BEAM-PRESSURE.md) independently check the pressure reconstruction. The continuous coupled reference for the new model remains a long-window validation task.

| Reconstruction | Minimum Cₗ | Maximum Cₗ | Mean Cₗ | Final tip y (mm) | Minimum wall clearance (mm) | Unconverged samples |
|---|---:|---:|---:|---:|---:|---:|
| Kernel mean | -133.3056 | 256.6606 | 39.1811 | 9.46982 | 109.94190 | 0 |
| Affine intercept | -1441.4876 | 1011.1366 | -4.5138 | 24.35018 | 113.09085 | 1 |

[Restart state](assets/beam-pressure-25s-state.npz) · [Per-step channels](assets/beam-affine-25s-branches.json)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_beam_pressure_sides.py
python benchmarks/xval_fsi2/verify_affine_beam_pressure.py --check-against docs/xval_fsi2/assets/affine-beam-pressure.json
python benchmarks/xval_fsi2/verify_developed_beam_pressure.py docs/xval_fsi2/assets/beam-pressure-25s-state.npz --affine-comparison --check-against docs/xval_fsi2/assets/beam-affine-25s-branches.json
```
