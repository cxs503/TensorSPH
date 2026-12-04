# Which load drives the FSI2 lift extrema?

Use both matched 20 mm fluid-side mean pressure trajectories with uniform or trapezoidal beam loads. Follow their conditions, time histories and restart controls at [25 s](FLUID-SIDE-QUADRATURE-25S.md), [35 s](FLUID-SIDE-QUADRATURE-35S.md) and [45 s](FLUID-SIDE-QUADRATURE-45S.md). Within each ten-second window find the steps of minimum and maximum whole-body lift. For each channel take half its signed difference between those same steps. Summing the three terms recovers the whole-body coefficient half-range. Negative terms reduce the excursion.

| Window (s) | Beam load quadrature | Total lift half-range | Beam pressure | Cylinder pressure | Viscous | Relative amplitude error |
|---|---|---:|---:|---:|---:|---:|
| 15–25 | uniform | 149.961 | 121.241 | 28.780 | -0.060 | 3101.6% |
| 15–25 | trapezoidal | 138.687 | 95.918 | 42.729 | 0.040 | 2860.9% |
| 25–35 | uniform | 158.510 | 127.157 | 31.369 | -0.016 | 3284.1% |
| 25–35 | trapezoidal | 166.709 | 146.283 | 20.496 | -0.069 | 3459.1% |
| 35–45 | uniform | 197.659 | 153.648 | 43.990 | 0.021 | 4119.9% |
| 35–45 | trapezoidal | 160.759 | 132.093 | 28.686 | -0.021 | 3332.1% |

Across the six measurements beam pressure accounts for 69.16% to 87.75% of the observed half-range. The independent published FSI2 periodic lift half-range is 234.2 N/m, or 4.684 after division by the source force scale of 50 N/m. Relative error is (observed − reference) / reference. This is a diagnostic comparison on coarse trajectories. Each tip periodicity gate and both extremum times are in the [regression record](assets/quadrature-lift-partition.json). The independent reference covers the whole-body force. [Turek–Hron benchmark](https://doi.org/10.1007/3-540-34596-5_15) · [Pinned force table](https://raw.githubusercontent.com/t7saeki/turek-hron/2bff8dfed59de0526e207fdfd94a51056461c718/README.md)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_lift_partition.py
python benchmarks/xval_fsi2/compare_quadrature_lift_extrema.py docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/quadrature-lift-partition.json
```
