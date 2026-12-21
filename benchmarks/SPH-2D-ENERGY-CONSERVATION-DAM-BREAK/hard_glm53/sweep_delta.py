"""Sweep density-diffusion (delta-SPH) coefficients on the B2 energy case.

Diagnostic driver: the production ``run_case`` with ``cfg.density_diffusion``
enabled (the Molteni & Colagrossi 2009 delta term, shipped in the solver but
off in this benchmark's default config). Used to size the noise-damping lever
before wiring the final fix.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from tensorsph.dam_break import DamBreakConfig, run_case


def run_one(Hdx, delta, a=0.2, t_end=0.8, c0=20.0):
    dx = 2 * a / Hdx
    cfg = DamBreakConfig(
        dx=dx, pool_width=10 * a, column_width=a, column_height=2 * a,
        sound_speed=c0, rho0=1000.0, gravity=9.81, viscosity=1.0e-6,
        max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=delta, adaptive_dt=False, hydrostatic_init=False)
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    t0 = time.perf_counter()
    run = run_case(cfg)
    elapsed = time.perf_counter() - t0
    E0 = 2 * 1000 * 9.81 * a ** 3
    ratios = [(k + p) / E0 for k, p in
              zip(run.kinetic_energy, run.potential_energy)]
    out = {"H_over_dx": Hdx, "delta": delta, "max_E_over_E0": max(ratios),
           "end_E_over_E0": ratios[-1], "escaped": run.escaped,
           "elapsed_seconds": elapsed,
           "times": run.times, "ratios": ratios,
           "front": run.front}
    print(f"H/dx={Hdx} delta={delta}: max E/E0={max(ratios):.4f} "
          f"end={ratios[-1]:.4f} escaped={run.escaped} ({elapsed:.0f} s)",
          flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.05, 0.1])
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    runs = []
    for Hdx in sorted(args.resolutions):
        for delta in args.deltas:
            runs.append(run_one(Hdx, delta))
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as fh:
            json.dump({"runs": runs}, fh)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
