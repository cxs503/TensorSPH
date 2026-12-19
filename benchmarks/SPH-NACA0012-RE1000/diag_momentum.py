"""Momentum-budget diagnostic for a SPH-NACA0012-RE1000 checkpoint.

Loads a checkpoint (positions, velocity, step) and evaluates one RHS to report

  * the instantaneous fluid-on-airfoil force (Cl, Cd),
  * the fluid-on-channel-wall force (what decelerates the periodic channel),
  * the implied mean-flow deceleration  ``-(F_airfoil + F_walls) / M_fluid``
    and the measured ``U_mean``,

so the force bookkeeping (Newton's third law on the pair terms) and the
unsteadiness of the free stream can be checked without a full run.

    PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/diag_momentum.py \
        --ckpt benchmarks/SPH-NACA0012-RE1000/out/checkpoint.pt --c-over-dx 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorsph.droplet_impact import calibrated_particle_mass, rhs  # noqa: E402
from tensorsph.naca0012 import (  # noqa: E402
    Naca0012Config,
    PeriodicPairCache,
    naca0012_particles,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--c-over-dx", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = Naca0012Config(dx=1.0 / args.c_over_dx, device="cpu")
    fluid, wall, na = naca0012_particles(cfg, torch.device("cpu"))
    d = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    pos, vel = d["positions"], d["velocity"]
    mass = torch.full((pos.shape[0],), calibrated_particle_mass(cfg))

    h = cfg.h_factor * cfg.dx
    cache = PeriodicPairCache(h, cfg.domain_Lx, cfg.pair_skin_factor)
    pairs = cache.get(pos, wall)
    rho, p, acc, loads = rhs(pos, vel, mass, cfg, pairs=pairs, wall=wall,
                             dt=cfg.dt, split=True, wrap_width=cfg.domain_Lx)
    R = loads["reaction"]
    F_air = R[:na].sum(dim=0)
    F_wall = R[na:].sum(dim=0)
    q = cfg.q_ref
    M = float(mass.sum())
    out = {
        "step": int(d["step"]),
        "t_sim_s": float(d["step"]) * cfg.dt,
        "mean_u": float(vel[:, 0].mean()),
        "mean_v": float(vel[:, 1].mean()),
        "max_speed": float(vel.norm(dim=-1).max()),
        "rho_min_over_rho0": float(rho.min() / cfg.rho0),
        "rho_max_over_rho0": float(rho.max() / cfg.rho0),
        "airfoil_Fx": float(F_air[0]), "airfoil_Fy": float(F_air[1]),
        "Cl_inst": float(F_air[1] / q), "Cd_inst": float(F_air[0] / q),
        "channel_wall_Fx": float(F_wall[0]), "channel_wall_Fy": float(F_wall[1]),
        "dU_dt_from_force_bookkeeping": float(-(F_air[0] + F_wall[0]) / M),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
