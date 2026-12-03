# Pressure reconstruction across opposite faces of a thin FSI2 beam

Enable `fluid_side_beam_pressure=True` or use `--fluid-side-beam-pressure` in the similarity runner. For each moving pressure station, keep fluid neighbours whose displacement from that station has positive projection on the outward normal. Normalize the cubic-spline weights of those neighbours. No support gives zero pressure and zero weight. Both strong and loose FSI2 steppers apply this choice to beam-pressure measurements; Aitken pressure-traction loading uses the same values. The independent WCSPH pair-reaction load and cylinder fit retain their own definitions.

Place a row of fluid samples one quarter spacing outside each face and prescribe +2 Pa on the upper side, −1 Pa on the lower. For a straight 0.35 m strip the net per-unit-depth force is −1.05 times the upper outward unit normal, in N/m. Use trapezoidal tributary lengths. Test four spacings and rotations of 0°, 37° and 90°. Columns below are for 37°.

| Spacing (mm) | All-neighbour force error | Fluid-side force error | All-neighbour maximum station pressure error (Pa) |
|---:|---:|---:|---:|
| 40 | 79.933402% | 4.73e-14% | 1.203989 |
| 20 | 43.396218% | 2.11e-14% | 0.661864 |
| 10 | 0.594432% | 3.34e-14% | 0.011087 |
| 5 | 0.000000% | 3.34e-14% | 0.000000 |

At 10 mm, also run the reflected-outlet, half-cell-clamp Turek–Hron similarity case from rest for 240 accepted steps, with Aitken cap six, matching the existing trajectory's equal tributary weights. The unmodified control reproduces the archived startup pressure lift, wall clearances and tip response. The fluid-side operator changes the beam pressure lift by at most 1.07192e-05 N/m over the first 0.12480 s. The periodic excitation and the large 15–25 s loads require a longer trajectory.

[Analytic and coupled results](assets/beam-pressure-sides.json) · [Observed lift excursions](LIFT-EXCURSIONS-25S.md)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_beam_pressure_sides.py
python benchmarks/xval_fsi2/verify_beam_pressure_sides.py docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/beam-pressure-sides.json
```
