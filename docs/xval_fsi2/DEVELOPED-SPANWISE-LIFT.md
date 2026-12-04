# Spatial contributions to the developed FSI2 lift excursion

Restart the same 10 mm half-clamp state at 25.00004 s in two pressure modes and advance 120 Aitken-coupled steps. Reproduce all nine archived channels in the [two-branch replay](DEVELOPED-BEAM-PRESSURE-SIDES.md). At each accepted step sum the upper and lower vertical pressure loads at matching beam stations. Check the station sum against recorded beam lift. Choose the maximum and minimum of the total (cylinder and beam pressure plus viscous) lift separately in each branch. Evaluate each station at those two times, take half its signed difference and divide by 2 N/m. Group the contributions by normalized reference station coordinate in [0,1/3), [1/3,2/3) and [2/3,1]. The five load channels sum to the total coefficient half-range. Negative contributions oppose the whole-body excursion.

| Pressure sampling | Total half-range | Root third | Middle third | Tip third | Cylinder pressure | Viscous |
|---|---:|---:|---:|---:|---:|---:|
| All neighbours | 172.2247 | 171.8039 | -9.5162 | -3.6597 | 14.0379 | -0.4413 |
| Fluid side | 194.9831 | 201.8824 | -17.6403 | -12.1608 | 22.9273 | -0.0255 |

At the two whole-body extrema the root third contributes 171.804 coefficient units with all neighbours and 201.882 with fluid-side sampling. Both the middle and tip thirds oppose this excursion in both branches. The independent continuous all-neighbour trajectory checks the restart. The [manufactured pressure jump on the two beam faces](BEAM-PRESSURE-SIDES.md) tests the traction integral. The published periodic lift-coefficient half-range is 4.684; the 0.0624 s continuation measures an immediate response. The public benchmark gives whole-body forces; the spatial contributions are solver diagnostics. [Station positions, contributions and extremum times](assets/developed-spanwise-lift.json) · [Three long windows on the 20 mm grid](QUADRATURE-LIFT-PARTITION.md)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_beam_pressure_sides.py
python benchmarks/xval_fsi2/compare_developed_spanwise_lift.py docs/xval_fsi2/assets/beam-pressure-25s-state.npz docs/xval_fsi2/assets/beam-pressure-25s-branches.json --check-against docs/xval_fsi2/assets/developed-spanwise-lift.json
```
