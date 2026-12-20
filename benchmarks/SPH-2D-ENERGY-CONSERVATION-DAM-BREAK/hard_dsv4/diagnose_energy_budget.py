"""Diagnostic: track the full energy budget of the B2 dam-break SPH run.

The benchmark gate measures *mechanical* energy E = E_k + E_p against the
exact initial value E0 = 2 rho g a^3.  In a weakly-compressible SPH solver the
Tait-EOS pressure field stores internal energy

    E_int = sum_i m_i p_i / ((gamma-1) rho_i)

which is *not* part of the mechanical budget.  If the total energy
E_tot = E_k + E_p + E_int is conserved, then a mechanical-energy rise above E0
is a physical internal->mechanical exchange and the gate (defined for the
incompressible limit) is the wrong instrument.  If E_tot itself grows, the
solver creates energy and the gate is correctly tripped.

This script re-implements the run loop (same rhs / boundary / neighbour-search
as ``tensorsph.dam_break.run_case``) and records, at every output step:

    * E_k, E_p, E_int, E_tot
    * the per-step pressure work and viscous dissipation (recomputed from the
      pair term, so the ff/fw split is available)

Usage:
    PYTHONPATH=src:. python \
      benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_dsv4/diagnose_energy_budget.py \
      --resolutions 16 24 --json-out /tmp/energy_budget.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from tensorsph.dam_break import DamBreakConfig, make_column, validate_case
from tensorsph.droplet_impact import (
    apply_boundary, pair_kernels, resolve_device, rhs, wall_lattice, wall_mass,
)
from tensorsph.neighbor_search import PairListCache


def exact_E0(a: float, rho0: float, g: float) -> float:
    return 2.0 * rho0 * g * a ** 3


def run_budget(cfg: DamBreakConfig, output_every: int):
    """Run the case and return the energy-budget time series."""
    validate_case(cfg)
    device = resolve_device(cfg.device)
    top = cfg.tank_top()
    positions, mass = make_column(cfg, device)
    wall = wall_lattice(cfg, device, top=top)
    velocity = torch.zeros_like(positions)
    n = positions.shape[0]
    nw = wall.shape[0]
    h = cfg.h_factor * cfg.dx
    skin = cfg.pair_skin_factor
    cache = (PairListCache(2.0 * h, skin * h, fluid_count=n) if skin > 0 else None)
    all_positions = torch.cat((positions, wall), dim=0)
    all_mass = torch.cat((mass, wall_mass(cfg, nw, device)), dim=0)

    gamma = cfg.gamma
    dt = cfg.dt
    elapsed = 0.0

    rows = []
    for step in range(cfg.steps + 1):
        if cache is None:
            pairs = None
        else:
            all_positions[:n] = positions
            pairs, _ = cache.get(all_positions)
        density, pressure, acc = rhs(positions, velocity, mass, cfg,
                                     pairs=pairs, wall=wall, dt=dt)
        if not torch.isfinite(acc).all():
            raise FloatingPointError(f"non-finite acceleration at step {step}")

        # --- energy at the start of the step (pre-update) ---
        ke = float(0.5 * (mass[:, None] * velocity.square()).sum())
        pe = float((mass * cfg.gravity * positions[:, 1]).sum())
        # Internal energy from the Tait EOS: p = B[(rho/rho0)^gamma - 1],
        # E_int = m p / ((gamma-1) rho).
        e_int = float((mass * pressure / ((gamma - 1.0) * density)).sum())
        e_tot = ke + pe + e_int

        # --- per-step work (symplectic Euler: v_new = v + dt a, x_new = x + dt v_new) ---
        # Pressure work on the fluid: W_p = sum_i m_i dt a_i^p . v_new.
        # Viscous work: W_v = sum_i m_i dt a_i^v . v_new.
        # Gravity work: W_g = sum_i m_i dt g . v_new (equals the E_p change).
        v_new = velocity + dt * acc
        if pairs is not None and pairs.numel():
            i, j = pairs.unbind(dim=1)
            delta = all_positions[i] - all_positions[j]
            _, grad_w = pair_kernels(delta, h)
            # Pad the fluid pressure/density with the wall-side values so the
            # pair term is defined for fluid-wall pairs too.  The wall carries
            # the Adami-extrapolated pressure; for the ff/fw split we use the
            # fluid-side value on the wall (the *total* pressure work on the
            # fluid is the same index_add the rhs performs, so it is exact).
            # Pad to n+nw: the wall side reuses the fluid field (the wall
            # pressure is the Adami extrapolation of the same field, so this
            # is a consistent approximation for the ff/fw split).
            p_pad = torch.cat((pressure, pressure))
            rho_pad = torch.cat((density, density))
            while p_pad.shape[0] < n + nw:
                p_pad = torch.cat((p_pad, pressure))
                rho_pad = torch.cat((rho_pad, density))
            p_pad = p_pad[:n + nw]
            rho_pad = rho_pad[:n + nw]
            p_i = p_pad[i]
            p_j = p_pad[j]
            rho_i = rho_pad[i]
            rho_j = rho_pad[j]
            pterm = (p_i / rho_i.square() + p_j / rho_j.square())
            acc_p = torch.zeros((n + nw, 2), dtype=positions.dtype, device=device)
            acc_p = acc_p.index_add(0, i, -all_mass[j, None] * pterm[:, None] * grad_w)
            acc_p = acc_p.index_add(0, j, all_mass[i, None] * pterm[:, None] * grad_w)
            acc_p_fluid = acc_p[:n]
            w_p = float((mass[:, None] * dt * (acc_p_fluid * v_new)).sum())
            # viscous work: acc - acc_pressure - gravity
            gravity_acc = torch.zeros_like(positions)
            gravity_acc[:, 1] = -cfg.gravity
            acc_visc = acc - acc_p_fluid - gravity_acc
            w_visc = float((mass[:, None] * dt * (acc_visc * v_new)).sum())
            w_grav = float((mass[:, None] * dt * (gravity_acc * v_new)).sum())
        else:
            w_p = w_visc = w_grav = 0.0

        if step % output_every == 0 or step == cfg.steps:
            rows.append({
                "step": step,
                "time": elapsed,
                "E_k": ke,
                "E_p": pe,
                "E_int": e_int,
                "E_tot": e_tot,
                "E_over_E0": (ke + pe) / exact_E0(cfg.column_width, cfg.rho0, cfg.gravity),
                "E_tot_over_E0": e_tot / exact_E0(cfg.column_width, cfg.rho0, cfg.gravity),
                "W_p": w_p,
                "W_visc": w_visc,
                "W_grav": w_grav,
            })

        # --- update (same as run_case) ---
        velocity = velocity + dt * acc
        positions = positions + dt * velocity
        apply_boundary(positions, velocity, cfg, top=top)
        elapsed += dt

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--nu", type=float, default=1.0e-6)
    parser.add_argument("--rho0", type=float, default=1000.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--tank-width", type=float, default=None)
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    a = float(args.a)
    E0 = exact_E0(a, args.rho0, args.g)
    print(f"energy-budget diagnostic: a={a} m, E0={E0:.4f} J/m", flush=True)

    out = []
    for Hdx in sorted(args.resolutions):
        dx = 2.0 * a / float(Hdx)
        cfg = DamBreakConfig(
            dx=dx,
            pool_width=args.tank_width if args.tank_width is not None else 10.0 * a,
            column_width=a,
            column_height=2.0 * a,
            sound_speed=args.c0,
            rho0=args.rho0,
            gravity=args.g,
            viscosity=args.nu,
            max_courant=args.max_courant,
            device="cpu",
            wall_friction=0.0,
            density_diffusion=0.0,
            adaptive_dt=False,
            hydrostatic_init=False,
        )
        cfg.dt = cfg.dt_from_courant()
        cfg.steps = int(round(args.t_end / cfg.dt))
        cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
        rows = run_budget(cfg, cfg.output_every)
        out.append({"H_over_dx": float(Hdx), "dx": dx, "dt": cfg.dt,
                    "steps": cfg.steps, "rows": rows})
        e0_mech = rows[0]["E_over_E0"]
        max_mech = max(r["E_over_E0"] for r in rows)
        e0_tot = rows[0]["E_tot_over_E0"]
        max_tot = max(r["E_tot_over_E0"] for r in rows)
        print(f"  H/dx={Hdx:g}: E0_mech={e0_mech:.5f} max_mech={max_mech:.5f} "
              f"E0_tot={e0_tot:.5f} max_tot={max_tot:.5f}", flush=True)

    json_path = args.json_out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "energy_budget.json")
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
