"""Probe which particles apply_boundary clamps, where, how deep, how fast.

Runs the production r24 case and logs every clamp event (position projection)
for a window of steps, plus per-step aggregates over the whole run.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from tensorsph.dam_break import DamBreakConfig, make_column, validate_case
from tensorsph.droplet_impact import (
    apply_boundary, boundary_box, resolve_device, wall_lattice,
)
from tensorsph.neighbor_search import PairListCache
import tensorsph.droplet_impact as di


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[24.0])
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    events = []          # (step, t, x, y_before, y_after, vx, vy) for logged steps
    per_step = []        # (step, t, n_clamped, dPE, dKE, min_y)
    log_steps = set()
    # log 6 windows of 20 steps spread over the run
    for frac in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
        s0 = int(frac * args.t_end * 2000)
        log_steps.update(range(s0, s0 + 20))

    for Hdx in args.resolutions:
        a = args.a
        dx = 2 * a / Hdx
        cfg = DamBreakConfig(
            dx=dx, pool_width=10 * a, column_width=a, column_height=2 * a,
            sound_speed=20.0, rho0=1000.0, gravity=9.81, viscosity=1.0e-6,
            max_courant=0.3, device="cpu", wall_friction=0.0,
            density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False)
        cfg.dt = cfg.dt_from_courant()
        cfg.steps = int(round(args.t_end / cfg.dt))
        validate_case(cfg)
        device = resolve_device(cfg.device)
        top = cfg.tank_top()
        positions, mass = make_column(cfg, device)
        wall = wall_lattice(cfg, device, top=top)
        velocity = torch.zeros_like(positions)
        h = cfg.h_factor * cfg.dx
        n = positions.shape[0]
        cache = PairListCache(2.0 * h, cfg.pair_skin_factor * h, fluid_count=n)
        all_positions = torch.cat((positions, wall), dim=0)
        x_min, x_max, y_min, y_max = boundary_box(cfg, top)
        tol = 0.25 * cfg.dx

        total_dpe = total_dke = 0.0
        n_events = 0
        min_y = 0.0
        depth_sum = 0.0
        for step in range(cfg.steps + 1):
            all_positions[:n] = positions
            pairs, _ = cache.get(all_positions)
            _, _, acc = di.rhs(positions, velocity, mass, cfg, pairs=pairs,
                               wall=wall, dt=cfg.dt)
            if step == cfg.steps:
                break
            velocity = velocity + cfg.dt * acc
            positions = positions + cfg.dt * velocity
            min_y = min(min_y, float(positions[:, 1].min()))
            y_before = positions[:, 1].clone()
            x_before = positions[:, 0].clone()
            v_before = velocity.clone()
            apply_boundary(positions, velocity, cfg, top=top)
            moved_y = (positions[:, 1] != y_before)
            moved_x = (positions[:, 0] != x_before)
            moved = moved_y | moved_x
            k = int(moved.sum())
            n_events += k
            dpe = float((mass * cfg.gravity * (positions[:, 1] - y_before)).sum())
            dke = float(0.5 * (mass[:, None]
                               * (velocity.square() - v_before.square())).sum())
            total_dpe += dpe
            total_dke += dke
            depth_sum += float((-y_before[moved_y]).sum()) if k else 0.0
            if step in log_steps and k:
                idx = torch.nonzero(moved).flatten()[:8]
                for i2 in idx:
                    events.append({
                        "step": step, "t": step * cfg.dt,
                        "x": float(positions[i2, 0]),
                        "y_before": float(y_before[i2]),
                        "y_after": float(positions[i2, 1]),
                        "x_before": float(x_before[i2]),
                        "vx": float(velocity[i2, 0]),
                        "vy": float(velocity[i2, 1]),
                        "zeroed_v": bool((moved_y[i2] & (y_before[i2] < y_min - tol))
                                         or (moved_x[i2] & (x_before[i2] < x_min - tol))
                                         or (moved_x[i2] & (x_before[i2] > x_max + tol))
                                         or (moved_y[i2] & (y_before[i2] > y_max + tol))),
                    })
            if step % 400 == 0:
                per_step.append({"step": step, "t": step * cfg.dt,
                                 "cum_events": n_events, "cum_dPE": total_dpe,
                                 "cum_dKE": total_dke, "min_y": min_y,
                                 "mean_depth": depth_sum / max(n_events, 1)})
        print(f"H/dx={Hdx}: events={n_events} dPE={total_dpe:+.3f} J "
              f"dKE={total_dke:+.3f} J min_y={min_y:.2e} "
              f"mean_depth={depth_sum / max(n_events, 1):.2e} m "
              f"({depth_sum / max(n_events, 1) / dx:.4f} dx)")
        if args.json_out:
            os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
            with open(args.json_out, "w") as fh:
                json.dump({"events": events, "per_step": per_step,
                           "totals": {"events": n_events, "dPE": total_dpe,
                                      "dKE": total_dke, "min_y": min_y}}, fh)
            print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
