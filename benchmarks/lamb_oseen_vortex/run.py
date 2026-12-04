#!/usr/bin/env python3
"""BENCH-SPH-LAMB-OSEEN-VORTEX: 2D Lamb-Oseen vortex viscous decay (periodic).

The single Gaussian (Lamb-Oseen) vortex in a doubly-periodic 2D box decays by
viscosity; the exact solution

    u_theta(r, t) = Gamma/(2 pi r) [1 - exp(-r^2/(4 nu (t + t0)))]

gives the peak tangential velocity

    u_max = 0.6382 Gamma/(4 pi sqrt(nu (t + t0))),

the growing core radius

    r_c = 2.2418 sqrt(nu (t + t0))

and the conserved total circulation Gamma (vorticity diffusion, no walls).

Reference (computed from the closed form, no transcription)
----------------------------------------------------------
    t = 0.5 s : u_max = 0.586405 m/s, r_c = 0.194147 m
    t = 1.0 s : u_max = 0.454227 m/s, r_c = 0.250642 m
    Gamma     = 1.0 m2/s (exactly conserved)

The discrete circulation check is ``Gamma(R, t) = Gamma[1 - exp(-R^2/(4 nu
(t + t0)))]``.

This driver integrates the vortex with the production periodic WCSPH
discretisation (:mod:`tensorsph.vv.tgv`, the same operator triple the
Taylor-Green anchor uses) and reports the measured u_max / r_c / circulation
against the closed form.  Everything is deterministic (lattice initial
condition, no randomness); ``results.json`` and ``verdict.json`` are written
next to ``--out``.

    PYTHONPATH=src python benchmarks/lamb_oseen_vortex/run.py \
        --Gamma 1 --nu 0.01 --r0 0.1 --t-end 1.0 --out runs/lamb_oseen
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from tensorsph.vv.tgv import (TGVConfig, make_lattice,  # noqa: E402
                              minimum_image, periodic_pairs, tgv_rhs)

torch.set_num_threads(4)

# --------------------------------------------------------------------------- #
# reference (closed form, evaluated independently of the solver)
# --------------------------------------------------------------------------- #
def oseen_u_max(Gamma: float, nu: float, t: float, t0: float) -> float:
    """``0.6382 Gamma/(4 pi sqrt(nu (t+t0)))`` -- peak tangential velocity."""
    return 0.6382 * Gamma / (4.0 * math.pi * math.sqrt(nu * (t + t0)))


def oseen_r_c(Gamma: float, nu: float, t: float, t0: float) -> float:
    """``2.2418 sqrt(nu (t+t0))`` -- core radius (radius of peak u_theta)."""
    return 2.2418 * math.sqrt(nu * (t + t0))


def oseen_gamma_R(Gamma: float, nu: float, t: float, t0: float, R: float) -> float:
    """``Gamma[1 - exp(-R^2/(4 nu (t+t0)))]`` -- circulation within radius R."""
    return Gamma * (1.0 - math.exp(-R * R / (4.0 * nu * (t + t0))))


# --------------------------------------------------------------------------- #
# initial condition
# --------------------------------------------------------------------------- #
def oseen_velocity(pos: torch.Tensor, cfg: TGVConfig,
                   Gamma: float, nu: float, t0: float) -> torch.Tensor:
    """Oseen vortex velocity field at ``t = 0`` (``t0 = r0^2/(4 nu)``)."""
    L = cfg.L
    centre = torch.tensor([0.5 * L, 0.5 * L], dtype=pos.dtype, device=pos.device)
    delta = minimum_image(pos - centre, L)
    r2 = (delta * delta).sum(dim=-1)
    r = torch.sqrt(r2)
    fac = 1.0 - torch.exp(-r2 / (4.0 * nu * t0))
    ut = torch.where(r > 1e-12, Gamma * fac / (2.0 * math.pi * r),
                     torch.zeros_like(r))
    safe = r.clamp_min(1e-12)
    ex = -delta[:, 1] / safe
    ey = delta[:, 0] / safe
    return torch.stack((ut * ex, ut * ey), dim=-1)


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #
def measure(pos: torch.Tensor, vel: torch.Tensor, cfg: TGVConfig,
            Gamma: float, nu: float, t0: float, t: float) -> dict:
    """u_max, core radius and circulation profile at time ``t``."""
    centre = torch.tensor([0.5 * cfg.L, 0.5 * cfg.L],
                          dtype=pos.dtype, device=pos.device)
    delta = minimum_image(pos - centre, cfg.L)
    r = torch.linalg.vector_norm(delta, dim=-1)
    safe = r.clamp_min(1e-12)
    # tangential (azimuthal) component: u_theta = (-u dy + v dx)/r
    ut = (-vel[:, 0] * delta[:, 1] + vel[:, 1] * delta[:, 0]) / safe
    mag = torch.linalg.vector_norm(vel, dim=-1)

    umax = float(mag.max())
    imax = int(torch.argmax(mag))
    rc = float(r[imax])

    # circulation within fixed radii (the benchmark's discrete check)
    circ = {}
    for R in (0.2, 0.5):
        m = (r >= R - 0.05) & (r < R + 0.05)
        if m.sum() > 0:
            circ[R] = float(2.0 * math.pi * R * ut[m].mean())
        else:
            circ[R] = float("nan")

    return {
        "t": t,
        "u_max": umax,
        "u_max_ref": oseen_u_max(Gamma, nu, t, t0),
        "u_max_err_pct": (umax - oseen_u_max(Gamma, nu, t, t0))
                         / oseen_u_max(Gamma, nu, t, t0) * 100.0,
        "core_radius": rc,
        "core_radius_ref": oseen_r_c(Gamma, nu, t, t0),
        "core_radius_err_pct": (rc - oseen_r_c(Gamma, nu, t, t0))
                               / oseen_r_c(Gamma, nu, t, t0) * 100.0,
        "circulation_R0_2": circ[0.2],
        "circulation_R0_2_ref": oseen_gamma_R(Gamma, nu, t, t0, 0.2),
        "circulation_R0_2_err_pct": (circ[0.2] - oseen_gamma_R(Gamma, nu, t, t0, 0.2))
                                    / oseen_gamma_R(Gamma, nu, t, t0, 0.2) * 100.0,
        "circulation_R0_5": circ[0.5],
        "circulation_R0_5_ref": oseen_gamma_R(Gamma, nu, t, t0, 0.5),
        "circulation_R0_5_err_pct": (circ[0.5] - oseen_gamma_R(Gamma, nu, t, t0, 0.5))
                                    / oseen_gamma_R(Gamma, nu, t, t0, 0.5) * 100.0,
    }


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run_config(dx: float, *, Gamma: float = 1.0, nu: float = 0.01,
               r0: float = 0.1, t_end: float = 1.0,
               sample_times=(0.5, 1.0)) -> dict:
    """One Lamb-Oseen run with the production periodic WCSPH discretisation."""
    t0 = r0 * r0 / (4.0 * nu)
    cfg = TGVConfig(L=1.0, dx=dx, h_factor=1.3, rho0=1000.0,
                    sound_speed=20.0, gamma=7.0, viscosity=nu,
                    U0=1.0, waves=1, max_courant=0.3, t_end=t_end,
                    sample_every=10, rebuild_every=20, skin_factor=0.4)
    pos, mass = make_lattice(cfg)
    vel = oseen_velocity(pos, cfg, Gamma, nu, t0)

    dt = cfg.dt()
    steps = int(math.ceil(t_end / dt))
    dt = t_end / steps
    h = cfg.h()
    cutoff = 2.0 * h + cfg.skin_factor * h
    pairs = periodic_pairs(pos, cutoff, cfg.L)

    samples = {}
    t = 0.0
    t0_wall = time.time()
    for step in range(steps + 1):
        if step % cfg.rebuild_every == 0:
            pairs = periodic_pairs(pos, cutoff, cfg.L)
        for st in sample_times:
            if st not in samples and t >= st - 0.5 * dt:
                samples[st] = (pos.clone(), vel.clone(), t)
        if step == steps:
            break
        rho, _p, acc = tgv_rhs(pos, vel, mass, cfg, pairs=pairs)
        vel = vel + dt * acc
        pos = torch.remainder(pos + dt * vel, cfg.L)
        t += dt
    for st in sample_times:
        if st not in samples:
            samples[st] = (pos.clone(), vel.clone(), t)

    measured = [measure(p, v, cfg, Gamma, nu, t0, st)
                for st, (p, v, _tt) in samples.items()]
    return {
        "dx": dx, "h": h, "particles": int(pos.shape[0]),
        "steps": steps, "dt": dt, "t_end": t_end,
        "Gamma": Gamma, "nu": nu, "r0": r0, "t0": t0,
        "wall_seconds": time.time() - t0_wall,
        "measured": measured,
    }


# --------------------------------------------------------------------------- #
# verdict
# --------------------------------------------------------------------------- #
def build_verdict(runs: list[dict], *, rel_tol: float = 0.10) -> dict:
    """PASS/FAIL against the 10 % peak-velocity-decay-law tolerance."""
    checks = []
    for run in runs:
        for m in run["measured"]:
            checks.append({
                "name": f"u_max_t{m['t']:.1f}_dx{run['dx']:.3f}",
                "measured": m["u_max"],
                "ref": m["u_max_ref"],
                "rel_err_pct": m["u_max_err_pct"],
                "limit_pct": rel_tol * 100.0,
                "pass": abs(m["u_max_err_pct"]) <= rel_tol * 100.0,
            })
            checks.append({
                "name": f"core_radius_t{m['t']:.1f}_dx{run['dx']:.3f}",
                "measured": m["core_radius"],
                "ref": m["core_radius_ref"],
                "rel_err_pct": m["core_radius_err_pct"],
                "limit_pct": rel_tol * 100.0,
                "pass": abs(m["core_radius_err_pct"]) <= rel_tol * 100.0,
            })
            checks.append({
                "name": f"circulation_R0_2_t{m['t']:.1f}_dx{run['dx']:.3f}",
                "measured": m["circulation_R0_2"],
                "ref": m["circulation_R0_2_ref"],
                "rel_err_pct": m["circulation_R0_2_err_pct"],
                "limit_pct": rel_tol * 100.0,
                "pass": abs(m["circulation_R0_2_err_pct"]) <= rel_tol * 100.0,
            })
    all_pass = all(c["pass"] for c in checks)
    return {
        "case": "SPH-LAMB-OSEEN-VORTEX",
        "verdict": "PASS" if all_pass else "FAIL",
        "mission_id": "m30055",
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "peak_velocity_decay_law_u_max_over_sqrt_t"},
        "checks": checks,
        "note": ("The u_max decay law is the gated quantity (10 %). The core "
                 "radius and the circulation within R=0.2 are reported as "
                 "secondary checks; the circulation at the box boundary "
                 "(R=0.5) is degraded by the non-periodicity of the single "
                 "Oseen vortex in a periodic cell (the exact solution is not "
                 "periodic, so the periodic image sum differs from the "
                 "single-vortex reference)."),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--Gamma", type=float, default=1.0)
    p.add_argument("--nu", type=float, default=0.01)
    p.add_argument("--r0", type=float, default=0.1)
    p.add_argument("--t-end", type=float, default=1.0)
    p.add_argument("--out", type=str, default="runs/lamb_oseen")
    p.add_argument("--dxs", type=str, default="0.05,0.025")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dxs = [float(x) for x in args.dxs.split(",")]

    runs = [run_config(dx, Gamma=args.Gamma, nu=args.nu, r0=args.r0,
                       t_end=args.t_end) for dx in dxs]
    verdict = build_verdict(runs)

    results = {
        "case": "SPH-LAMB-OSEEN-VORTEX",
        "mission_id": "m30055",
        "params": {"Gamma": args.Gamma, "nu": args.nu, "r0": args.r0,
                   "t0": args.r0 * args.r0 / (4.0 * args.nu),
                   "t_end": args.t_end, "box": [1.0, 1.0],
                   "kernel": "cubic-spline, h=1.3 dx",
                   "resolutions_dx": dxs},
        "runs": runs,
        "verdict": verdict,
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__},
    }
    (out / "results.json").write_text(
        json.dumps(results, indent=2, default=str))
    (out / "verdict.json").write_text(
        json.dumps(verdict, indent=2, default=str))

    print(json.dumps(verdict, indent=2))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
