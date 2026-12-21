"""Gravity-off control: is the floor-pair power the hydrostatic-support ratchet?

With g=0 the column does not collapse (no drive), the wall carries no weight,
and the floor pressure extrapolation has no body term. If the spurious growth
disappears, the pump is tied to the hydrostatic support, not to the impact.
"""
from __future__ import annotations

import argparse
import json

from tensorsph.dam_break import DamBreakConfig, run_case


def run(Hdx, g, a=0.2, t_end=0.8, c0=20.0):
    dx = 2 * a / Hdx
    cfg = DamBreakConfig(
        dx=dx, pool_width=10 * a, column_width=a, column_height=2 * a,
        sound_speed=c0, rho0=1000.0, gravity=g, viscosity=1.0e-6,
        max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False)
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    run = run_case(cfg)
    E0 = 2 * 1000 * 9.81 * a ** 3
    ratios = [(k + p) / E0 for k, p in
              zip(run.kinetic_energy, run.potential_energy)]
    print(f"H/dx={Hdx} g={g}: max E/E0={max(ratios):.4f} end={ratios[-1]:.4f} "
          f"KE_end={run.kinetic_energy[-1]:.3f} J", flush=True)
    return {"H_over_dx": Hdx, "g": g, "max": max(ratios), "end": ratios[-1],
            "KE_end": run.kinetic_energy[-1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    out = [run(24, 9.81), run(24, 0.0)]
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh)
