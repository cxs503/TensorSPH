# Hard-H8 Step5: energy-stable B2 dam break

This directory is an opt-in, isolated fix for
`SPH-2D-ENERGY-CONSERVATION-DAM-BREAK`. It does not modify the production
solver or any shared benchmark spec/result/verdict file.

## Run

```bash
PYTHONPATH=src:. python \
  benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_step5/run.py \
  --mode both --resolutions 16 24 --every-step \
  --json-out artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/step5/final_every_step.json
```

The fixed driver uses explicit midpoint RK2 plus the linear Monaghan
artificial-viscosity term (`alpha=0.003`, fluid-fluid approaching pairs only).
The production semi-implicit Euler path remains the default and is unchanged.

## Files

- `fixed_run.py`: fixed-step RK2 driver with the existing `DamBreakRun` output
  contract; rejects shifting/TVC/adaptive-dt configurations explicitly.
- `energy_fix.py`: runtime-only artificial-viscosity patch, restored on exit.
- `run.py`: baseline/fixed comparison, energy gates, and the predeclared front
  regression gate (`max |front_fixed-front_baseline| <= 0.03 m`).
- `diagnose.py`: controlled ablations used for root-cause exclusion.
- `instrumented_run.py`: exact discrete energy/power budget for the baseline.
- `make_figures.py`, `make_report.py`: render evidence from JSON, without
  hand-copied numerical results.

## Scope and limitations

The fix is scoped to the fixed-step, static-wall B2 dam break. Artificial
viscosity is numerical dissipation and should be revalidated before transfer to
other cases. The required H/dx=16 and 24 runs pass both energy and front
regression gates; supplementary H/dx=12 does not pass the same front tolerance
and is not included in the acceptance claim.
