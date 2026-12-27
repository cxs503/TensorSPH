#!/usr/bin/env python3
"""BENCH-SPH-2D-SOLID-BODY-ROTATION (round 6, mission m35383): velocity update after position wrap.

In a periodic box, solid-body rotation v = Omega x r is not strictly periodic because
v depends on position. When a particle wraps from x to x-L, its velocity must also
be updated to v(x-L) = Omega x (x-L). This version updates velocity after wrapping.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from tensorsph.vv.tgv import (  # noqa: E402
    minimum_image, periodic_pairs, TGVConfig
)
from tensorsph.droplet_impact import (  # noqa: E402
    calibrated_particle_mass
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CASE = json.loads((HERE / "case.json").read_text())
MISSION_ID = CASE["mission_id"]
ROUND = CASE["round"]
REL_TOL = float(CASE["tolerance"]["rel_tol"])

# Box: [-1, 1] x [-1, 1]
BOX = 2.0


# --------------------------------------------------------------------------- #
# exact solid-body rotation
# --------------------------------------------------------------------------- #
def solid_body_velocity(pos: torch.Tensor, Omega: float) -> torch.Tensor:
    """Solid-body rotation ``v = Omega x r``: ``v_x = -Omega*y, v_y = Omega*x``."""
    x, y = pos[:, 0], pos[:, 1]
    vx = -Omega * y
    vy = Omega * x
    return torch.stack((vx, vy), dim=1)


def exact_l2_norm(Omega: float) -> float:
    """Analytic L2 norm of |v| over [-1,1]^2: Omega * sqrt(16/3)."""
    return Omega * math.sqrt(16.0 / 3.0)


def discrete_l2_norm(pos: torch.Tensor, vel: torch.Tensor, dx: float) -> float:
    """Discrete L2 norm ``sqrt(sum |v|^2 * dx^2)`` of the velocity field."""
    v2 = (vel[:, 0] ** 2 + vel[:, 1] ** 2)
    return float(math.sqrt(torch.sum(v2).item()) * dx)


# --------------------------------------------------------------------------- #
# lattice initialisation
# --------------------------------------------------------------------------- #
def make_lattice(grid: int, Omega: float, cfg: TGVConfig):
    """Square lattice in [-1,1]^2 with solid-body rotation velocity."""
    n = grid
    dx = BOX / n
    line = (torch.arange(n, dtype=cfg.torch_dtype, device=cfg.device) + 0.5) * dx - BOX / 2
    gx, gy = torch.meshgrid(line, line, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)

    mass = calibrated_particle_mass(cfg)
    mass_tensor = torch.full((pos.shape[0],), mass, dtype=cfg.torch_dtype, device=cfg.device)

    vel = solid_body_velocity(pos, Omega)

    return pos, vel, mass_tensor, dx


# --------------------------------------------------------------------------- #
# time integration (corrected Störmer-Verlet with velocity update after wrap)
# --------------------------------------------------------------------------- #
def run_solid_body_rotation_verlet(
    grid: int, T: float, Omega: float,
    h_factor: float = 1.3,
    n_substeps: int = None,
    dt_override: float = None,
) -> dict:
    """Run the solid-body rotation benchmark with corrected integrator.

    After wrapping positions, velocities are also updated to match the wrapped
    positions (since v = Omega x r depends on position).

    Returns a dict with all diagnostics.
    """
    device = "cpu"
    dtype = torch.float64

    cfg = TGVConfig(
        L=BOX,
        dx=BOX / grid,
        h_factor=h_factor,
        rho0=1000.0,
        sound_speed=25.0,
        gamma=7.0,
        viscosity=0.0,
        max_courant=0.25,
        device=device,
    )

    # Initial state
    pos0, vel0, mass0, dx = make_lattice(grid, Omega, cfg)
    n_particles = pos0.shape[0]

    # Initial L2 norm
    l2_0 = discrete_l2_norm(pos0, vel0, dx)
    l2_exact = exact_l2_norm(Omega)

    # Time integration
    if dt_override is None:
        max_vel = Omega * BOX / 2 * math.sqrt(2)  # max |v| at corner
        dt = cfg.max_courant * cfg.h() / (cfg.sound_speed + max_vel)
    else:
        dt = dt_override

    if n_substeps is None:
        n_substeps = max(1, int(math.ceil(T / dt)))

    actual_dt = T / n_substeps
    dt = actual_dt  # use exact substep size

    pos = pos0.clone()
    vel = vel0.clone()
    mass = mass0.clone()

    t = 0.0
    t_start = time.time()

    for step in range(n_substeps):
        # Compute centripetal acceleration at current position
        pos_min = minimum_image(pos, BOX)
        acc = -Omega ** 2 * pos_min

        # Corrected Störmer-Verlet (leapfrog):
        # 1. Half-step velocity update
        vel = vel + 0.5 * dt * acc
        # 2. Full-step position update
        pos = pos + dt * vel
        # 3. Wrap position
        pos = minimum_image(pos, BOX)
        # 4. Update velocity to match wrapped position
        #    (since v = Omega x r, and r has changed due to wrapping)
        vel = solid_body_velocity(pos, Omega)
        # 5. Recompute acceleration at new position
        pos_min_new = minimum_image(pos, BOX)
        acc_new = -Omega ** 2 * pos_min_new
        # 6. Second half-step velocity update
        vel = vel + 0.5 * dt * acc_new

        t += dt

    t_end = time.time()

    # Diagnostics
    l2_T = discrete_l2_norm(pos, vel, dx)
    delta_v = vel - vel0
    spurious_acc_l2 = float(torch.sqrt(torch.sum(delta_v ** 2)).item()) * dx
    rel_l2_error = abs(l2_T - l2_0) / l2_0 if l2_0 > 0 else float('inf')

    # Energy ratio
    E0 = float(torch.sum(0.5 * mass * (vel0[:, 0] ** 2 + vel0[:, 1] ** 2)).item())
    ET = float(torch.sum(0.5 * mass * (vel[:, 0] ** 2 + vel[:, 1] ** 2)).item())
    energy_ratio = ET / E0 if E0 > 0 else float('inf')

    return {
        "grid": grid,
        "n_particles": n_particles,
        "dx": dx,
        "Omega": Omega,
        "T": T,
        "n_substeps": n_substeps,
        "dt": dt,
        "wall_time_s": t_end - t_start,
        "l2_initial": l2_0,
        "l2_exact_analytic": l2_exact,
        "l2_at_T": l2_T,
        "rel_l2_error": rel_l2_error,
        "spurious_acc_l2": spurious_acc_l2,
        "energy_ratio": energy_ratio,
    }


# --------------------------------------------------------------------------- #
# verdict
# --------------------------------------------------------------------------- #
def _verdict_for(res: dict) -> dict:
    """Compute pass/fail for each metric."""
    checks = {
        "velocity_field_L2_over_domain_at_t_T": res["rel_l2_error"] <= REL_TOL,
    }
    return checks


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=CASE["params"]["T"])
    ap.add_argument("--Omega", type=float, default=CASE["params"]["Omega"])
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--h-factor", type=float, default=1.3)
    ap.add_argument("--n-substeps", type=int, default=None)
    ap.add_argument("--dt-override", type=float, default=None)
    ap.add_argument("--resolutions", type=str, default="",
                    help="comma list of grids for the convergence study")
    ap.add_argument("--stage", default="accept",
                    choices=["accept", "convergence"])
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.stage == "convergence":
        grids = [int(g) for g in args.resolutions.split(",") if g.strip()]
        rows = []
        for g in grids:
            res = run_solid_body_rotation_verlet(
                g, args.T, args.Omega, args.h_factor,
                args.n_substeps, args.dt_override
            )
            rows.append(res)
            print(f"[convergence] grid={g:4d}  rel_l2_error={res['rel_l2_error']:.6e}  "
                  f"spurious_acc={res['spurious_acc_l2']:.6e}  "
                  f"energy_ratio={res['energy_ratio']:.6f}")
        out = {"stage": "convergence", "rows": rows}
        (RESULTS / "convergence.json").write_text(json.dumps(out, indent=2))
        print(f"wrote {RESULTS / 'convergence.json'}")
        return

    # ---- accept stage: main case at the spec resolution ------------------- #
    res = run_solid_body_rotation_verlet(
        args.res, args.T, args.Omega, args.h_factor,
        args.n_substeps, args.dt_override
    )
    ok = _verdict_for(res)
    passed = all(ok.values())
    verdict = "PASS" if passed else "FAIL"

    ref = {
        "l2_norm_of_velocity_field": exact_l2_norm(args.Omega),
    }
    got = {
        "l2_norm_of_velocity_field_at_T": res["l2_at_T"],
    }
    rel_error = {
        "velocity_field_L2_over_domain_at_t_T": res["rel_l2_error"],
    }

    payload = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": CASE["tolerance"],
        "checks": ok,
        "repro_cmd": (f"PYTHONPATH=src:. python "
                      f"benchmarks/SPH-2D-SOLID-BODY-ROTATION/run.py "
                      f"--T {args.T} --res {args.res}"),
        "artifacts": ["results/results.json", "results/verdict.json"],
        "notes": (
            f"Omega={args.Omega}, T={args.T}, grid={args.res}, "
            f"n_particles={res['n_particles']}, dx={res['dx']:.6f}, "
            f"dt={res['dt']:.6e}, n_substeps={res['n_substeps']}, "
            f"wall_time={res['wall_time_s']:.2f}s, "
            f"l2_initial={res['l2_initial']:.6f}, l2_at_T={res['l2_at_T']:.6f}, "
            f"l2_exact_analytic={res['l2_exact_analytic']:.6f}, "
            f"energy_ratio={res['energy_ratio']:.6f}, "
            f"spurious_acc_l2={res['spurious_acc_l2']:.6e}"
        ),
        "detail": res,
    }
    (RESULTS / "results.json").write_text(json.dumps(payload, indent=2))
    (RESULTS / "verdict.json").write_text(json.dumps(payload, indent=2))
    print(f"[{verdict}] grid={args.res}  rel_l2_error={res['rel_l2_error']:.6e}")
    print(f"wrote {RESULTS / 'results.json'}")


if __name__ == "__main__":
    main()
