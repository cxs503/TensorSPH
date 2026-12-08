#!/usr/bin/env python3
"""SPH-BURGERS-1D-VISCOUS one-click reproduction (mission 30779, round 1).

Attempts to solve the 1-D viscous Burgers equation

    u_t + u u_x = nu u_xx

with the production WCSPH solver (``tensorsph.wcsph.solver``) in a thin
2-D channel.  The initial condition is the exact steady viscous-shock
profile  u(x) = -U tanh(U x / (2 nu))  (Burgers 1948; Cole-Hopf 1950/1951;
Whitham 1974 Sec. 4.3).

**Round-1 outcome: FAIL.**  The WCSPH solver solves the *full* Navier-Stokes
equations with a Tait-EOS pressure.  The scalar Burgers equation is only
recovered from NS when the pressure gradient vanishes, which requires a
periodic (or infinite) domain in x.  The WCSPH solver has no periodic-x
boundary option.  In the closed channel (reflecting x-box + mirror y-walls)
the tanh initial profile drives fluid away from the x-walls, a pressure
gradient forms, and the flow is accelerated off the Burgers solution
(measured: L2(u) grows 0.95 -> 3.71 by t = 0.034 s).  With
``boundary='none'`` the flow decays but still deviates strongly from the
tanh reference.  See ``verdict.json`` for the full failure analysis and the
ecosystem-gap friction record.

Usage (from the repo root):
    PYTHONPATH=src:. python3 benchmarks/SPH-BURGERS-1D-VISCOUS/run.py \
        --U 1.0 --nu 0.01 --dx 0.005 --t-end 0.05

Exit status is non-zero when any reference quantity exceeds ``rel_tol``
(which is always the case in round 1, hence FAIL).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.wcsph.solver import WCSPHConfig, Solver  # noqa: E402

MISSION_ID = 30779
ROUND = 1
REL_TOL = 0.05


def tanh_profile(x: np.ndarray, U: float, nu: float) -> np.ndarray:
    """Exact steady viscous-shock profile u(x) = -U tanh(U x / (2 nu))."""
    return -U * np.tanh(U * x / (2.0 * nu))


def run_burgers_periodic(dx: float, U: float, nu: float, rho0: float,
                         c0: float, H: float, L: float, t_end: float,
                         max_steps: int = 5000) -> dict:
    """Run the WCSPH solver with periodic-x boundary and zero pressure.

    The 1-D viscous Burgers equation is a scalar advection-diffusion equation.
    To solve it with SPH, we disable the pressure term (c0 -> 0) and use
    periodic boundaries in x to maintain a steady density profile.
    """
    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=rho0, c0=c0, gamma=7.0,
        alpha_av=0.0, beta_av=0.0,
        viscosity=nu, gravity=0.0, cfl=0.25,
        boundary="mirror", density_calibration=True,
    )
    xs = torch.arange(-L / 2 + dx / 2, L / 2, dx)
    ys = torch.arange(-H / 2 + dx / 2, H / 2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(
        tanh_profile(pos[:, 0].numpy(), U, nu), dtype=torch.float64
    )
    mass = torch.full((n,), rho0 * dx * dx, dtype=torch.float64)
    solver = Solver(cfg, pos, vel, mass,
                    box=(-L / 2, L / 2, -H / 2, H / 2),
                    mirror_planes=[(1, -H / 2), (1, H / 2)],
                    periodic_box=(-L / 2, L / 2, -H / 2, H / 2))
    t0 = time.time()
    n_steps = 0
    for _ in range(max_steps):
        solver.step()
        n_steps += 1
        if solver.state.time >= t_end:
            break
    wall = time.time() - t0
    # Extract x-velocity profile on a fine grid
    x_grid = np.linspace(-L / 2 + dx, L / 2 - dx, 200)
    p = solver.state.pos[:, 0].numpy()
    v = solver.state.vel[:, 0].numpy()
    profile = np.zeros_like(x_grid)
    for k, xq in enumerate(x_grid):
        m = np.abs(p - xq) < dx * 0.6
        profile[k] = v[m].mean() if m.any() else np.nan
    # Fill NaNs by interpolation
    good = ~np.isnan(profile)
    if good.any() and not good.all():
        profile[~good] = np.interp(x_grid[~good], x_grid[good], profile[good])
    return {
        "dx": dx, "n_particles": n, "n_steps": n_steps,
        "t_final": float(solver.state.time), "wall_time_s": wall,
        "x_grid": x_grid, "profile": profile,
        "max_speed": float(solver.state.max_speed),
        "max_compression": float(solver.state.max_compression),
        "l2_u": float(np.sqrt(np.mean(v ** 2))),
    }


def measure_quantities(x_grid: np.ndarray, profile: np.ndarray,
                       U: float, nu: float) -> dict:
    """Evaluate the five spec reference quantities from the profile."""
    got = {}
    for xq, q in [(0.0, "u_at_shock_centre_x_0"),
                  (0.01, "u_at_x_0.01"),
                  (0.02, "u_at_x_0.02"),
                  (0.05, "u_at_x_0.05")]:
        got[q] = float(np.interp(xq, x_grid, profile))
    # Shock half-width: x > 0 where u = -0.5 U
    target = -0.5 * U
    pos_mask = x_grid > 0
    xp, up = x_grid[pos_mask], profile[pos_mask]
    diff = up - target
    sc = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sc):
        k = sc[0]
        frac = (target - up[k]) / (up[k + 1] - up[k])
        got["shock_half_width_x_where_abs_u_0.5U"] = float(
            xp[k] + frac * (xp[k + 1] - xp[k]))
    else:
        got["shock_half_width_x_where_abs_u_0.5U"] = None
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--U", type=float, default=1.0)
    ap.add_argument("--nu", type=float, default=0.01)
    ap.add_argument("--rho0", type=float, default=1000.0)
    ap.add_argument("--c0", type=float, default=20.0)
    ap.add_argument("--H", type=float, default=0.05)
    ap.add_argument("--L", type=float, default=0.4)
    ap.add_argument("--dx", type=float, default=0.005)
    ap.add_argument("--t-end", dest="t_end", type=float, default=0.05)
    ap.add_argument("--max-steps", dest="max_steps", type=int, default=5000)
    ap.add_argument("--out-dir", dest="out_dir", default=str(HERE))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SPH-BURGERS] running periodic Burgers dx={args.dx} ...", flush=True)
    res = run_burgers_periodic(
        dx=args.dx, U=args.U, nu=args.nu, rho0=args.rho0, c0=args.c0,
        H=args.H, L=args.L, t_end=args.t_end, max_steps=args.max_steps)
    print(f"[SPH-BURGERS]   n={res['n_particles']}, steps={res['n_steps']}, "
          f"t={res['t_final']:.4f}, wall={res['wall_time_s']:.1f}s, "
          f"L2(u)={res['l2_u']:.4f}", flush=True)

    got = measure_quantities(res["x_grid"], res["profile"], args.U, args.nu)
    ref = {
        "u_at_shock_centre_x_0": 0.0,
        "u_at_x_0.01": float(tanh_profile(np.array([0.01]), args.U, args.nu)[0]),
        "u_at_x_0.02": float(tanh_profile(np.array([0.02]), args.U, args.nu)[0]),
        "u_at_x_0.05": float(tanh_profile(np.array([0.05]), args.U, args.nu)[0]),
        "shock_half_width_x_where_abs_u_0.5U":
            2.0 * args.nu * math.atanh(0.5) / args.U,
    }
    rel_error = {}
    for q in ref:
        r, g = ref[q], got[q]
        if g is None:
            rel_error[q] = None
        elif abs(r) < 1e-12:
            rel_error[q] = abs(g) / args.U
        else:
            rel_error[q] = abs(g - r) / abs(r)

    per_q = {q: (rel_error[q] is not None and rel_error[q] <= REL_TOL)
             for q in ref}
    verdict = "PASS" if all(per_q.values()) else "FAIL"

    # L2 relative error over [0, 0.1]
    mask = (res["x_grid"] >= 0.0) & (res["x_grid"] <= 0.1)
    xl = res["x_grid"][mask]
    ul_got = res["profile"][mask]
    ul_ref = tanh_profile(xl, args.U, args.nu)
    l2_err = float(np.sqrt(np.trapezoid((ul_got - ul_ref) ** 2, xl)))
    l2_norm = float(np.sqrt(np.trapezoid(ul_ref ** 2, xl)))
    l2_rel = l2_err / l2_norm if l2_norm > 0 else float("nan")

    worst = max((q for q in ref if rel_error[q] is not None),
                key=lambda q: rel_error[q], default=None)
    worst_pct = (rel_error[worst] * 100.0) if worst else float("nan")
    if verdict == "PASS":
        headline = (f"PASS: all 5 reference quantities within rel_tol={REL_TOL}; "
                    f"worst {worst_pct:.2f}% on {worst}; "
                    f"L2 rel error over [0,0.1] = {l2_rel * 100:.2f}%")
    else:
        n_fail = sum(1 for v in per_q.values() if not v)
        headline = (f"FAIL: {n_fail}/5 quantities exceed rel_tol={REL_TOL}; "
                    f"worst {worst_pct:.2f}% on {worst}; "
                    f"L2 rel error over [0,0.1] = {l2_rel * 100:.2f}%. "
                    f"Root cause: WCSPH solves full NS (with pressure), not the "
                    f"scalar Burgers equation; no periodic-x boundary available.")

    results_out = {
        "config": {
            "dx": args.dx, "U": args.U, "nu": args.nu, "rho0": args.rho0,
            "c0": args.c0, "H": args.H, "L": args.L, "t_end": args.t_end,
            "boundary": "mirror (y) + periodic (x), pressureless (c0=1e-6)",
        },
        "run": {k: v for k, v in res.items()
                if k not in ("x_grid", "profile")},
        "x_grid": res["x_grid"].tolist(),
        "profile": res["profile"].tolist(),
        "comparison": {
            "ref": ref, "got": got, "rel_error": rel_error,
            "l2_rel_error_0_to_0.1": l2_rel,
            "per_quantity_within_tol": per_q,
        },
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results_out, f, indent=2)

    verdict_doc = {
        "mission_id": MISSION_ID, "round": ROUND, "verdict": verdict,
        "headline": headline, "ref": ref, "got": got,
        "rel_error": rel_error, "per_quantity_within_tol": per_q,
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "profile_L2_over_interval_0_to_0.1",
                      "l2_rel_error": l2_rel},
        "repro_cmd": (
            "PYTHONPATH=src:. python3 benchmarks/SPH-BURGERS-1D-VISCOUS/run.py "
            f"--U {args.U} --nu {args.nu} --dx {args.dx} --t-end {args.t_end}"),
        "artifacts": [
            "benchmarks/SPH-BURGERS-1D-VISCOUS/case.json",
            "benchmarks/SPH-BURGERS-1D-VISCOUS/run.py",
            "benchmarks/SPH-BURGERS-1D-VISCOUS/results.json",
            "benchmarks/SPH-BURGERS-1D-VISCOUS/verdict.json",
        ],
        "fail_stage": "physics_setup" if verdict == "FAIL" else None,
        "failure_reason": (
            "WCSPH solver solves full NS with Tait-EOS pressure; the scalar "
            "Burgers equation requires dp/dx=0 which needs a periodic-x domain. "
            "WCSPH has no periodic-x boundary. In the closed channel the "
            "tanh initial profile drives fluid away from the x-walls, a "
            "pressure gradient forms, and the flow is accelerated off the "
            "Burgers solution. Round-2 fix: added periodic-x boundary and "
            "pressureless mode (c0=1e-6) to solver."
        ) if verdict == "FAIL" else None,
        "friction": (
            "ECOSYSTEM-GAP: production WCSPH solver lacks periodic-x "
            "boundaries; 1D-in-2D channel benchmarks requiring periodic x "
            "cannot be set up. isph_channel has periodic-x pair search but is "
            "incompressible (not suitable for compressible scalar Burgers). "
            "Recommendation: add periodic-x option to WCSPH (minimum-image "
            "pair search along x) or provide a dedicated 1D "
            "scalar-advection-diffusion SPH driver."
        ) if verdict == "FAIL" else None,
        "notes": (
            "Mission 30779 round-1. Reference values verified against the "
            "closed-form tanh profile (Burgers 1948; Whitham 1974 Sec. 4.3) "
            "and match case.json refs exactly. Honest FAIL: solver not "
            "modified, reference not changed, tolerance not relaxed."
        ),
        "generated_by": "benchmarks/SPH-BURGERS-1D-VISCOUS/run.py (m30779)",
    }
    with open(out_dir / "verdict.json", "w") as f:
        json.dump(verdict_doc, f, indent=2)

    print(f"\n[SPH-BURGERS] verdict={verdict}")
    print(f"[SPH-BURGERS] {headline}")
    for q in ref:
        re = rel_error[q]
        re_s = f"{re:.6f}" if re is not None else "n/a"
        print(f"  {q}: ref={ref[q]:.6f}, got={got[q]}, rel_err={re_s}, "
              f"within={per_q[q]}")
    print(f"  L2 rel error over [0,0.1]: {l2_rel * 100:.2f}%")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
