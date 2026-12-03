# Source and persistence of excessive FSI2 lift

Use the [four reflected-outlet trajectories](HALF-CLAMP-SPACING-25S.md) at Re = 100, density ratio 10 and Ae = 1400. On the same 15–25 s window identify samples outside the independent Turek–Hron periodic lift envelope: Cₗ = 0.0176 ± 4.684. The published dimensional entries, mean 0.88 N/m and half-range 234.2 N/m, use 0.5 ρU²D = 50 N/m. The similarity-scaled simulation uses 2 N/m. For each complete history, compare the full half-range, the half-range over converged coupling steps and half the distance between empirical 2.5% and 97.5% quantiles. The latter two are sensitivity diagnostics. Periodic acceptance still uses the original full physical window and its wall and stationarity gates.

| Clamp | Spacing (mm) | Samples | Unconverged | Outside periodic envelope | Full half-range | Converged half-range | Central 95% half-width |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 20 | 9615 | 0 | 90.36% | 131.174 | 131.174 | 72.498 |
| full | 10 | 19231 | 0 | 95.06% | 449.880 | 449.880 | 165.134 |
| half | 20 | 9615 | 0 | 90.03% | 121.814 | 121.814 | 70.066 |
| half | 10 | 19231 | 3 | 95.52% | 398.080 | 398.080 | 171.690 |

All four force half-ranges persist when restricted to converged samples. At the 10 mm half-clamp positive lift peak (22.05632 s), the fitted cylinder pressure contributes 41.180, beam pressure 385.592 and viscous traction 0.128 to Cₗ = 426.899. Each component is read at the same accepted step. These samples localize the numerical discrepancy to sustained loads, with beam pressure dominant at this peak. The split does not by itself identify which pressure approximation causes the bias.

[All component extrema and counts](assets/lift-excursions-25s.json) · [Independent Turek–Hron benchmark](https://doi.org/10.1007/3-540-34596-5_15)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_lift_excursions.py tests/test_fsi2_spacing_clamp_controls.py
python benchmarks/xval_fsi2/compare_lift_excursions.py docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/lift-excursions-25s.json
```
