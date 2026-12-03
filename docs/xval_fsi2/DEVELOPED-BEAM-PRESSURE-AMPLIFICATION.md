# Limit noise amplification in FSI2 beam pressure extrapolation

At a fluid-side wall station let A be the sum of the absolute coefficients that map neighbour pressures to the affine intercept. For independent perturbations of magnitude at most 1 Pa, A Pa is the largest possible intercept perturbation. The kernel mean has nonnegative weights of unit sum. For A above the chosen bound B, retain the fraction (B−1)/(A−1) of the difference between the affine intercept and kernel mean. The triangle inequality gives an effective coefficient one-norm at most B. Coefficients still sum to one. Rank-deficient stations use the kernel mean. In the similarity driver select `--fluid-side-beam-pressure --affine-beam-pressure --beam-pressure-amplification-limit 2`. The default fit has no amplification limit.

Use B = 2 as an experimental bound: in one dimension extrapolation to zero from d and 3d gives coefficients 1.5 and −0.5. A regression instead places rows at 1 and 1.1, giving an unlimited one-norm of 21. Test the production pressure response to individual basis inputs, all-ones pressure, and the sign pattern attaining the one-norm, at limits 1, 2 and 4.

Restart the same 10 mm half-cell-clamp trajectory at 25.00004 s. Independent all-particle enumeration and singular value decomposition recover each beam station's actual limited coefficients in the first traction evaluation. Of 70 covered stations, 43 receive a reduced affine fraction. The largest limited coefficient one-norm is 1.9992; the largest pressure outside the neighbouring sample range is 1949.1097 Pa. An amplification bound controls response to perturbations while still allowing extrapolation.

Advance both branches for 120 accepted steps to 25.06244 s. As in the [unlimited comparison](DEVELOPED-BEAM-AFFINE-TRACTION.md), add pressure and viscous lift and divide by 2 N/m. The unlimited trajectory reproduces the previously archived per-step channels. Each branch comparison reproduced independently. This short window measures the developed-state response; judging the periodic FSI2 benchmark requires a longer integration.

| Fit | Minimum Cₗ | Maximum Cₗ | Mean Cₗ | Final tip y (mm) | Unconverged samples |
|---|---:|---:|---:|---:|---:|
| Unlimited | -1441.4876 | 1011.1366 | -4.5138 | 24.35018 | 1 |
| B = 2 | -270.9676 | 367.6334 | 33.8451 | 17.69713 | 0 |

[Independent station coefficients and pressures](assets/beam-amplification-25s-stencil.json) · [Trajectory signals](assets/beam-amplification-25s-branches.json)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_beam_pressure_sides.py tests/test_fsi2_similarity_corrected_run.py
python benchmarks/xval_fsi2/verify_developed_pressure_stencil.py docs/xval_fsi2/assets/beam-pressure-25s-state.npz --amplification-limit 2 --check-against docs/xval_fsi2/assets/beam-amplification-25s-stencil.json
python benchmarks/xval_fsi2/verify_developed_beam_pressure.py docs/xval_fsi2/assets/beam-pressure-25s-state.npz --affine-comparison --amplification-limit 2 --check-against docs/xval_fsi2/assets/beam-amplification-25s-branches.json
```
