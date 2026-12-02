# FSI2 material and response audit

The dimensional comparison uses the canonical 2.5 m channel and the published FSI2 half ranges. The archived SPHinXsys record uses a shorter channel. [Material decks, response units and reference hashes](FSI2_REFERENCE_CORRECTION.md)

## Historical TensorSPH material defaults

| group | value | FSI2 target | rel. error | consumed by rod model |
|---|---|---|---|---|
| `Re` | 100 | 100 | +0.00 % | yes |
| `Ae` | 100000 | 1400 | +7042.86 % | yes |
| `rho_s_over_rho_f` | 1 | 10 | -90.00 % | yes |
| `poisson_s` | 0.3 | 0.4 | -25.00 % | no (informational) |
| `slenderness` | 17.5 | 17.5 | +0.00 % | yes |

## Canonical materials at 0.2 m/s

| group | value | FSI2 target | rel. error | consumed by rod model |
|---|---|---|---|---|
| `Re` | 100 | 100 | +0.00 % | yes |
| `Ae` | 1400 | 1400 | +0.00 % | yes |
| `rho_s_over_rho_f` | 10 | 10 | +0.00 % | yes |
| `poisson_s` | 0.4 | 0.4 | +0.00 % | no (informational) |
| `slenderness` | 17.5 | 17.5 | +0.00 % | yes |

![Normalized stiffness and static scaling estimate](assets/fig_fsi2_similarity_groups.png)

## Archived upstream tip records

| run | samples | mean tip x [m] | mean tip y [m] | tip x amp [m] | tip y amp [m] |
|---|---|---|---|---|---|
| Run_0 | 107 | 0.5823 | 0.2028 | 0.0156 | 0.0797 |
| Run_4 | 107 | 0.5819 | 0.2004 | 0.0156 | 0.0827 |
| Run_9 | 107 | 0.5828 | 0.1991 | 0.0156 | 0.0768 |

| quantity | reference [m] | OSS record [m] | rel. error | <15 % | <3 % |
|---|---|---|---|---|---|
| tip_x_amplitude | 0.0124 | 0.0156 | +25.22 % | FAIL | FAIL |
| tip_y_amplitude | 0.0806 | 0.0797 | -1.16 % | PASS | PASS |

![Physical tip histories](assets/fig_fsi2_reference_tip.png)

The archived mean viscous force in the streamwise direction converts to 45.1157 N/m. Its coefficient is 0.90231. The whole-body drag reference includes pressure as well as viscous load. [Numerical results](assets/similarity_audit_results.json)
