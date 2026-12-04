# FSI2 cylinder pressure with degree-adaptive reconstruction

Two prescribed pressure fields provide independent station references, evaluated directly at the wall coordinates in metres. The affine field is 1+0.8x−0.6y and the quadratic field adds 1.5x²−2xy+2y². Use h=0.03 m with support radius 2h, a flat wall from x=−0.5 to 0.5 at y=0, and a disk of radius 0.2 m centred at (2,2) m. Both reconstructions solve identifiable quadratic stencils. At deficient stations the baseline uses a kernel mean and the adaptive method attempts an affine fit before using the mean. Error is max absolute station error divided by max absolute reference pressure on the same stations.

| Geometry | h/Δx | Field | Stations | Mean fallback error (%) | Affine fallback error (%) |
|---|---:|---|---:|---:|---:|
| flat_wall | 1.3 | affine | 43 | 1.4016 | 3.1721e-14 |
| flat_wall | 1.3 | quadratic | 43 | 2.9821 | 0.097831 |
| closed_disk | 1.3 | affine | 54 | 1.3706 | 1.8142e-11 |
| closed_disk | 1.3 | quadratic | 54 | 1.4308 | 0.025395 |
| flat_wall | 3.0 | affine | 100 | 1.586e-14 | 1.586e-14 |
| flat_wall | 3.0 | quadratic | 100 | 2.5019e-14 | 2.5019e-14 |
| closed_disk | 3.0 | affine | 126 | 5.5511e-14 | 5.5511e-14 |
| closed_disk | 3.0 | quadratic | 126 | 6.4095e-14 | 6.4095e-14 |

Replay 240 coupled steps at 20 mm spacing from the 35 s checkpoint. Compare against the independently archived linear run in exposed-tip-developed-sides.npz. All 31 other channels match at every sample. The coefficient scale is 2.0000000000000004 N/m. This short-window comparison measures reconstruction sensitivity. It does not establish physical force accuracy.

| 分量 / component | 一次拟合均值 | 自适应均值 | 一次拟合半幅 | 自适应半幅 | RMS 力差 (N/m) |
|---|---:|---:|---:|---:|---:|
| drag | 0.383233 | -1.66877 | 42.1405 | 82.8414 | 40.3427 |
| lift | 4.28335 | 8.20298 | 122.295 | 138.028 | 41.5705 |

On the sparse flat wall, quadratic-field error drops from 2.9821% to 0.09783%, while the short-window drag coefficient half-range grows from 42.14 to 82.84. The linear observer remains the default. A sensitivity study on perturbed pressure data is needed before selecting a higher-degree observer for unsteady loads.

## Reproduce

```bash
export PYTHONPATH=.:src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_quadratic_affine_wall_pressure.py tests/test_quadratic_wall_pressure_rank.py
python benchmarks/xval_fsi2/verify_wall_degree_fallback.py
python benchmarks/xval_fsi2/verify_developed_quadratic_cylinder.py docs/xval_fsi2/assets/fluid-side-quadrature-45s
```

Both JSON outputs were reproduced twice. The mixed-rank regression checks that an adaptive neighbour cannot change the intercept at a resolved quadratic station. The coupled driver exposes the observer with `--cylinder-load-arm quadratic_affine`; the default is the linear fit.

[Analytic field results](assets/fluid-side-quadrature-45s/degree-adaptive-wall-fields.json) · [Coupled replay](assets/fluid-side-quadrature-45s/developed-degree-adaptive-cylinder.json)

[冻结几何上的 1 Pa 压力扰动界](FSI2-CYLINDER-PRESSURE-SENSITIVITY.md)
