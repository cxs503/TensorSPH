"""Energy-budget diagnostic for the B2 dam-break energy-conservation case.

Mirrors ``tensorsph.dam_break.run_case`` step for step (same rhs, same
integrator, same boundary, same pair cache) but additionally records the
Tait-EOS internal energy

    E_int(t) = sum_i m_i * e(rho_i),   e(rho) = B/(gamma-1) * ((rho/rho0)^(gamma-1) - 1),
    B = rho0 * c0^2 / gamma,

so the full budget  E_k + E_p + E_int  can be checked against E0.  This is the
quantitative evidence chain for the root-cause question: is the mechanical
energy growth a numerical artifact (non-conservative pressure closure /
integrator) or a physical process (internal -> mechanical conversion)?

Run:
    PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_qw38/diagnose_energy.py \
        --Hdx 24 --t-end 0.8 --out artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/qw38/diag_r24.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

from tensorsph.dam_break import (DamBreakConfig, make_column,  # noqa: E402
                                 validate_case)
from tensorsph.droplet_impact import (apply_boundary, resolve_device,  # noqa: E402
                                      rhs, wall_lattice)
from tensorsph.neighbor_search import PairListCache  # noqa: E402


def exact_E0(a, rho0, g):
    return 2.0 * rho0 * g * a ** 3


def internal_energy(rho, cfg):
    """Tait-EOS specific internal energy (unclamped), J/kg."""
    bulk = cfg.rho0 * cfg.sound_speed ** 2 / cfg.gamma
    ratio = (rho / cfg.rho0).clamp_min(0.01)
    return bulk / (cfg.gamma - 1.0) * (ratio.pow(cfg.gamma - 1.0) - 1.0)


def internal_energy_clamped(rho, cfg):
    """Clamped-EOS specific internal energy (>=0), J/kg.

    The clamped pressure p = max(0, p_tait) is conservative with
    e(rho) = max(0, B/(gamma-1) * ((rho/rho0)^(gamma-1) - 1)), which
    satisfies p = rho * de/drho.  This is the internal energy consistent
    with the pressure the solver actually uses.
    """
    return internal_energy(rho, cfg).clamp_min(0.0)


def run_instrumented(cfg):
    validate_case(cfg)
    device = resolve_device(cfg.device)
    top = cfg.tank_top()
    positions, mass = make_column(cfg, device)
    wall = wall_lattice(cfg, device, top=top)
    velocity = torch.zeros_like(positions)
    h = cfg.h_factor * cfg.dx
    fluid_count = positions.shape[0]
    skin = cfg.pair_skin_factor
    cache = (PairListCache(2.0 * h, skin * h, fluid_count=fluid_count)
             if skin > 0 else None)
    all_positions = torch.cat((positions, wall), dim=0)

    dt = cfg.dt
    times, E_k, E_p, E_int, E_int_c, rho_min, rho_max, n_tension = [], [], [], [], [], [], [], []
    for step in range(cfg.steps + 1):
        if cache is None:
            pairs = None
        else:
            all_positions[:fluid_count] = positions
            pairs, _ = cache.get(all_positions)
        density, pressure, acc = rhs(positions, velocity, mass, cfg,
                                     pairs=pairs, wall=wall, dt=dt)
        if step % cfg.output_every == 0 or step == cfg.steps:
            ek = float(0.5 * (mass[:, None] * velocity.square()).sum())
            ep = float((mass * cfg.gravity * positions[:, 1]).sum())
            ei = float((mass * internal_energy(density, cfg)).sum())
            ei_c = float((mass * internal_energy_clamped(density, cfg)).sum())
            times.append(step * dt)
            E_k.append(ek)
            E_p.append(ep)
            E_int.append(ei)
            E_int_c.append(ei_c)
            rho_min.append(float(density.min()))
            rho_max.append(float(density.max()))
            n_tension.append(int((density < cfg.rho0).sum()))
        if step == cfg.steps:
            break
        velocity = velocity + dt * acc
        positions = positions + dt * velocity
        apply_boundary(positions, velocity, cfg, top=top)
    return times, E_k, E_p, E_int, E_int_c, rho_min, rho_max, n_tension


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=float, default=0.2)
    p.add_argument("--t-end", type=float, default=0.8)
    p.add_argument("--Hdx", type=float, default=24.0)
    p.add_argument("--c0", type=float, default=20.0)
    p.add_argument("--nu", type=float, default=1.0e-6)
    p.add_argument("--rho0", type=float, default=1000.0)
    p.add_argument("--g", type=float, default=9.81)
    p.add_argument("--max-courant", type=float, default=0.3)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    a = args.a
    dx = 2.0 * a / args.Hdx
    cfg = DamBreakConfig(
        dx=dx,
        pool_width=10.0 * a,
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

    E0 = exact_E0(a, args.rho0, args.g)
    t0 = time.perf_counter()
    times, E_k, E_p, E_int, E_int_c, rho_min, rho_max, n_tension = run_instrumented(cfg)
    elapsed = time.perf_counter() - t0

    E_mech = [k + p_ for k, p_ in zip(E_k, E_p)]
    E_tot = [m + e for m, e in zip(E_mech, E_int)]
    E_tot_c = [m + e for m, e in zip(E_mech, E_int_c)]
    i_max = max(range(len(E_mech)), key=lambda i: E_mech[i])
    out = {
        "H_over_dx": args.Hdx, "dx": dx, "dt": cfg.dt, "steps": cfg.steps,
        "elapsed_seconds": elapsed, "E0": E0,
        "max_E_mech_over_E0": max(E_mech) / E0,
        "max_E_tot_over_E0": max(E_tot) / E0,
        "min_E_tot_over_E0": min(E_tot) / E0,
        "max_E_tot_clamped_over_E0": max(E_tot_c) / E0,
        "min_E_tot_clamped_over_E0": min(E_tot_c) / E0,
        "E_tot_clamped_end_over_E0": E_tot_c[-1] / E0,
        "E_int_clamped_at_max_over_E0": E_int_c[i_max] / E0,
        "E_mech_end_over_E0": E_mech[-1] / E0,
        "E_int_end_over_E0": E_int[-1] / E0,
        "t_at_max_E_mech": times[i_max],
        "E_int_at_max_E_mech_over_E0": E_int[i_max] / E0,
        "E_tot_at_max_E_mech_over_E0": E_tot[i_max] / E0,
        "rho_min_over_rho0_at_max": rho_min[i_max] / args.rho0,
        "rho_max_over_rho0_at_max": rho_max[i_max] / args.rho0,
        "n_tension_at_max": n_tension[i_max],
                "times": times, "E_k": E_k, "E_p": E_p, "E_int": E_int,
        "E_int_clamped": E_int_c, "E_mech": E_mech, "E_tot": E_tot,
        "E_tot_clamped": E_tot_c,
        "rho_min_over_rho0": rho_min, "rho_max_over_rho0": rho_max,
        "n_tension": n_tension,
    }
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh)
    print(f"H/dx={args.Hdx:g}: {elapsed:.1f}s  "
          f"max E_mech/E0={out['max_E_mech_over_E0']:.4f}  "
          f"max E_tot/E0={out['max_E_tot_over_E0']:.4f}  "
          f"min E_tot/E0={out['min_E_tot_over_E0']:.4f}")
    print(f"  at t={out['t_at_max_E_mech']:.4f}s: E_int/E0={out['E_int_at_max_E_mech_over_E0']:+.4f} "
          f"E_tot/E0={out['E_tot_at_max_E_mech_over_E0']:.4f} "
          f"rho_min/rho0={out['rho_min_over_rho0_at_max']:.4f} "
          f"n_tension={out['n_tension_at_max']}")
    print(f"  E_mech_end/E0={out['E_mech_end_over_E0']:.4f}  E_int_end/E0={out['E_int_end_over_E0']:+.4f}")
    print(f"  E_tot_clamped: max={out['max_E_tot_clamped_over_E0']:.4f} min={out['min_E_tot_clamped_over_E0']:.4f} end={out['E_tot_clamped_end_over_E0']:.4f} (E0=1.0)")
    print(f"  at max E_mech: E_int_clamped/E0={out['E_int_clamped_at_max_over_E0']:+.4f}")


if __name__ == "__main__":
    main()
