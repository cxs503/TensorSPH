# Restarted FSI2 pressure-side comparison at 25 seconds

Branch the same complete 10 mm half-clamp state at 25.00004 s, following the [25-second simulation](HALF-CLAMP-SPACING-25S.md). Retain fluid positions, velocities, masses, beam positions and velocities, nodal load, Aitken relaxation factor and inlet accumulators. Advance both branches for 120 accepted steps to 25.06244 s with identical controls, selecting only the beam pressure support. The all-neighbour branch matches the independently continued 35-second run on all nine recorded comparison channels at every step. The [numeric restart and continuous reference](assets/beam-pressure-25s-state.npz) use numeric arrays and JSON controls, SHA-256 `b4ea54f8e3eb8479bfe01d5fe2a73efc3dd24292125d458530b0a8cfe556645a`.

| Fluid side only | Minimum Cₗ | Maximum Cₗ | Mean Cₗ | Final tip y (mm) | Minimum wall clearance (mm) | Unconverged samples |
|---|---:|---:|---:|---:|---:|---:|
| False | -145.96465 | 198.48468 | 27.54462 | 6.53053 | 108.16224 | 0 |
| True | -133.30556 | 256.66063 | 39.18112 | 9.46982 | 109.94190 | 0 |

Compute Cₗ from the fitted pressure plus total viscous lift, divided by 2 N/m. This 0.0624 s branch test isolates the immediate response to a pressure-operator change on a moving beam. Periodic force and amplitude scoring requires a long continuous run of each formulation. The [analytic thin-strip pressure check](BEAM-PRESSURE-SIDES.md) provides a separate pressure-jump reference.

[Per-step signals](assets/beam-pressure-25s-branches.json)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_developed_beam_pressure.py docs/xval_fsi2/assets/beam-pressure-25s-state.npz --check-against docs/xval_fsi2/assets/beam-pressure-25s-branches.json
```
