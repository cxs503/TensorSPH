# FSI2 parameter and time-coverage checks

The canonical material groups agree with the archived SPHinXsys material inputs. The geometric comparison must also account for channel length. The historical survey and the solver defaults remain in the table for reproducibility. [Dimensional inputs and reference units](FSI2_REFERENCE_CORRECTION.md)

| Source | Evidence | Check | Value | Relative error | Status |
| --- | --- | --- | --- | --- | --- |
| survey doc table | SECONDARY | reynolds | 20 | -80.00 % | fail |
| survey doc table | SECONDARY | mean_of_parabola | 0.2 | -0.00 % | pass |
| survey doc table | SECONDARY | normalised_stiffness | 100000 | +7042.86 % | fail |
| survey doc table | SECONDARY | slenderness | 17.5 | +0.00 % | pass |
| survey doc table | SECONDARY | density_ratio | 1 | -90.00 % | fail |
| survey doc table | SECONDARY | poisson_s | 0.3 | -25.00 % | fail |
| FSI2Case defaults | DEFAULT | reynolds | 100 | +0.00 % | pass |
| FSI2Case defaults | DEFAULT | mean_of_parabola | 0.2 | +0.00 % | pass |
| FSI2Case defaults | DEFAULT | normalised_stiffness | 100000 | +7042.86 % | fail |
| FSI2Case defaults | DEFAULT | slenderness | 17.5 | +0.00 % | pass |
| FSI2Case defaults | DEFAULT | density_ratio | 1 | -90.00 % | fail |
| FSI2Case defaults | DEFAULT | poisson_s | 0.3 | -25.00 % | fail |
| declared dimensionless target | SECONDARY | reynolds | — | not run | not_run |
| declared dimensionless target | SECONDARY | normalised_stiffness | 1400 | +0.00 % | pass |
| declared dimensionless target | SECONDARY | density_ratio | 10 | +0.00 % | pass |
| declared dimensionless target | SECONDARY | poisson_s | 0.4 | +0.00 % | pass |
| archived upstream fsi2.h | VERBATIM | reynolds | — | not run | not_run |
| archived upstream fsi2.h | VERBATIM | normalised_stiffness | 1400 | +0.00 % | pass |
| archived upstream fsi2.h | VERBATIM | density_ratio | 10 | +0.00 % | pass |
| archived upstream fsi2.h | VERBATIM | poisson_s | 0.4 | +0.00 % | pass |

## Dimensional reconstruction

| Source | Evidence | Mean speed (m/s) | Maximum speed (m/s) | Dynamic viscosity (Pa s) | E (Pa) | Density ratio | Ae | Re | L/t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paper_target | SECONDARY | 1.000 | 1.500 | 1.000 | 1.400e+06 | 10.00 | 1400 | 100.0 | 17.50 |
| upstream_consistent | VERBATIM | 1.000 | 1.500 | 1.000 | 1.400e+06 | 10.00 | 1400 | 100.0 | 17.50 |

| Material setup | Target | Ae error | Density ratio error | Failed groups |
| --- | --- | --- | --- | --- |
| paper_target | declared target | +0.00 % | +0.00 % | none |
| paper_target | upstream groups | +0.00 % | +0.00 % | none |
| upstream_consistent | declared target | +0.00 % | +0.00 % | none |
| upstream_consistent | upstream groups | +0.00 % | +0.00 % | none |

## Measurement window

The upstream time series gives an estimated period of 1.5286 s after rescaling to the probe inlet speed. The 40-step probe covers 0.0045 estimated cycles. The amplitude criterion requires 3 cycles.

| Resolution | Time step (s) | Steps for amplitude | Steps for statistics | Estimated fluid particles |
| --- | --- | --- | --- | --- |
| dx=0.020 m | 1.733e-04 | 26457 | 88187 | 2500 |
| dx=0.010 m | 8.667e-05 | 52913 | 176374 | 10250 |
| dx=0.005 m | 4.333e-05 | 105825 | 352748 | 41000 |

![Material consistency and time coverage](fig_parameter_gate.png)
