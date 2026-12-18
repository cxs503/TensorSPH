#!/usr/bin/env python
"""Probe: effect of surface_pressure_closure on the 3-D dam-break front.

Runs the SPH-3D-DAMBREAK-MARTIN-MOYCE case with surface_pressure_closure
on/off at a/dx in {6, 10, 16} and reports the front trajectory samples plus
stability diagnostics.  Used to decide whether the free-surface pressure
closure is the root-cause fix for the slow front (R1, mission 32613).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorsph.dam_break_3d import DamBreak3DConfig, run_case  # noqa: E402


def interp(tv, zv, tq):
    for i in range(1, len(tv)):
        if tv[i] >= tq:
            t0, t1 = tv[i - 1], tv[i]
            v0, v1 = zv[i - 1], zv[i]
            w = (tq - t0) / (t1 - t0) if t1 > t0 else 0
            return v0 + w * (v1 - v0)
    return zv[-1]


def run_one(a_over_dx: int, spc: bool, t_end: float = 0.15) -> dict:
    a = 0.2
    H = 0.4
    depth = 0.2
    dx = a / a_over_dx
    cfg = DamBreak3DConfig(
        dx=dx, tank_height=0.5, tank_depth=depth,
        column_width=a, column_depth=depth, column_height=H,
        pool_width=2.5, pool_depth=0.5,
        sound_speed=25.0, rho0=1000.0, gamma=7.0, gravity=9.81,
        h_factor=1.3, viscosity=0.001, wall_layers=3, device="cpu",
        hydrostatic_init=True, density_calibration=True,
        surface_pressure_closure=spc,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(math.ceil(t_end / cfg.dt))
    cfg.output_every = max(1, cfg.steps // 200)
    t0 = time.time()
    run = run_case(cfg, seed=12345)
    wall = time.time() - t0
    tau, za = run.dimensionless(cfg)
    got = {f"tau_{t:.3f}": interp(tau, za, t) for t in [0.452, 0.904, 1.356]}
    return {
        "a_over_dx": a_over_dx,
        "spc": spc,
        "steps": run.steps_taken,
        "sim_t": run.simulated_time,
        "max_speed": run.max_speed,
        "mass_drift": run.mass_drift,
        "energy_drift": run.energy_drift,
        "escaped": run.escaped,
        "got": got,
        "za_end": za[-1],
        "tau_end": tau[-1],
        "wall_s": wall,
    }


def main():
    out = os.path.join(HERE, "spc_probe_results.json")
    results = []
    for spc in (False, True):
        for adx in (6, 10, 16):
            r = run_one(adx, spc)
            results.append(r)
            print(f"a/dx={r['a_over_dx']} spc={r['spc']}: wall={r['wall_s']:.0f}s "
                  f"steps={r['steps']} max_speed={r['max_speed']:.2f} "
                  f"mass_drift={r['mass_drift']:.1e} energy_drift={r['energy_drift']:.3f} "
                  f"got={ {k: round(v, 3) for k, v in r['got'].items()} } "
                  f"za_end={r['za_end']:.3f}", flush=True)
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
