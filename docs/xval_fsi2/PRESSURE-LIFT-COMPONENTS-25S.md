# Lift fluctuations across three beam pressure reconstructions

Use the [complete matched 20 mm FSI2 trajectories and restart controls](PRESSURE-RECONSTRUCTION-25S.md). Evaluate every accepted step between 15 and 25 s. The published Turek–Hron periodic lift coefficient is 0.0176 ± 4.684. Count samples outside that interval and recompute the lift half-range using only converged coupling steps. At each accepted step split total lift into beam pressure, cylinder pressure and viscous contributions. Subtract each channel mean and compute its population covariance with total lift. The three signed covariances sum to the total population variance. A negative value indicates cancellation. The shares describe these fully coupled trajectories, so changing the reconstruction can also change the flow and beam motion. The periodicity and wall gates are recorded with each pressure case.

| Pressure | Outside / samples | Lift half-range | Converged half-range | Total variance | Beam covariance | Cylinder covariance | Viscous covariance |
|---|---:|---:|---:|---:|---:|---:|---:|
| All neighbours | 8656 / 9615 | 121.8137 | 121.8137 | 1303.6351 | 1001.7963 | 302.2077 | -0.3689 |
| Fluid side | 8769 / 9615 | 149.9612 | 149.9612 | 1703.1469 | 1407.5179 | 295.8724 | -0.2433 |
| Fluid side, limited affine | 9167 / 9615 | 297.4888 | 297.4888 | 6095.1568 | 5696.7180 | 398.7341 | -0.2953 |

The last four columns are in squared lift-coefficient units. The force normalization and the source benchmark are documented in the [excursion control](LIFT-EXCURSIONS-25S.md). [Component extrema, quantiles and variance budgets](assets/pressure-lift-components-25s.json)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_lift_excursions.py
python benchmarks/xval_fsi2/compare_pressure_lift_components.py docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/pressure-lift-components-25s.json
```
