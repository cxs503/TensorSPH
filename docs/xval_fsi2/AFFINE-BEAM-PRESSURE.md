# Pressure gradient and clamp moment on a thin strip

Use the FSI2 beam geometry with length L = 0.35 m and thickness 0.02 m. Let s be the distance along the beam from its clamp and d the distance outward from each face, both in metres. Prescribe p₊ = 2 + 4s + 6d Pa and p₋ = −1 − 2s − 3d Pa. Place particles at d = dx/4 and 3dx/4. Rotate the geometry and fields together through 0°, 37° and 90°. For each of four particle spacings compare the one-sided kernel mean, the pooled affine fit, and the affine fit with an outward normal for each wall station. In the latter fit collinear neighbours fall back to the one-sided kernel mean; an empty support has zero weight.

At the wall, the pressure jump is 3 + 6s Pa. With n the upper face normal the exact force per unit span is −(3L + 3L²)n N/m. The signed clamp moment per unit span is −(1.5L² + 2L³) N·m/m. With uniformly spaced stations and composite trapezoidal loading, the force integral is exact and the moment differs from the continuous integral by −L Δs². Use the actual station spacing Δs = L/(M−1), where M counts the stations on one face. This reference separates pressure-reconstruction error from load quadrature error.

| Particle spacing (mm) at 37° | One-sided mean force error (%) | Pooled affine force error (%) | One-sided affine force error (%) | One-sided affine absolute moment error (N·m/m) |
|---:|---:|---:|---:|---:|
| 40 | 3.99852 | 65.955 | 1.2e-13 | 0.000875 |
| 20 | 1.99629 | 47.306 | 5.02e-14 | 0.0001674805 |
| 10 | 0.99780 | 6.1103 | 1.75e-14 | 3.70891e-05 |
| 5 | 0.49887 | 7.8323e-15 | 7.83e-15 | 9.005461e-06 |

Across twelve spacing/angle combinations, the one-sided fit's maximum relative force error is 1.2e-15 and its maximum absolute difference from the discrete trapezoidal moment is 2.22e-15 N·m/m. Two independent executions produced identical records. This benchmark prescribes the pressure field. The moving-beam response to a change in pressure reconstruction requires a separate time integration.

[Pressure, force and moment for every run](assets/affine-beam-pressure.json) · [Uniform pressure jump](BEAM-PRESSURE-SIDES.md) · [Developed FSI2 restart](DEVELOPED-BEAM-PRESSURE-SIDES.md)

```sh
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python -m pytest -q tests/test_fsi2_beam_pressure_sides.py
python benchmarks/xval_fsi2/verify_affine_beam_pressure.py --check-against docs/xval_fsi2/assets/affine-beam-pressure.json
```
