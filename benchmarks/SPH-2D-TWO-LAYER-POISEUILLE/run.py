#!/usr/bin/env python3
"""SPH-2D-TWO-LAYER-POISEUILLE -- benchmark-spec entry point (mission 34883, R1).

Two immiscible Newtonian fluids of equal density in a plane channel, driven by a
constant pressure gradient.  The bottom layer (``0 <= y < h1``) has kinematic
viscosity ``nu1``, the top layer (``h1 <= y <= H``) has ``nu2``.  No-slip walls
at ``y = 0`` and ``y = H``, periodic in ``x``.  The reference is the exact
two-layer Poiseuille profile, which is *evaluated at run time* from the closed
form (zero transcription)::

    u1(y) = -(G/(2 mu1)) y^2 + A1 y                 0   <= y <= h1
    u2(y) = -(G/(2 mu2)) y^2 + A2 y + B2            h1  <= y <= H

    A1 = [(G/(2 mu2))(H^2 - h1^2) + (G/(2 mu1)) h1^2] / [h1 + (mu1/mu2)(H - h1)]
    A2 = (mu1/mu2) A1,        B2 = (G/(2 mu2)) H^2 - A2 H

The constants satisfy, identically: no-slip at both walls, continuity of
velocity and of shear stress ``mu du/dy`` at ``y = h1`` (checked in
:func:`verify_reference`).

Numerics
--------
The production WCSPH path, unmodified: ``tensorsph.droplet_impact.rhs`` (Tait
EOS, summation density, Morris/Brookshaw viscous operator) with the
per-particle viscosity extension ``rhs(..., nu_field=...)`` -- the same
extension pinned by ``tests/test_case_poiseuille_powerlaw.py``.  A fluid/fluid
pair carries ``0.5 (nu_i + nu_j)``, so the interface exchanges momentum with
the arithmetic-mean viscosity, the standard SPH treatment of an immiscible
couple.  The material label (and hence ``nu``) is fixed at build time from the
initial row: particles with ``y < h1`` carry ``nu1``, the rest ``nu2``.  The
no-slip walls are the mirror (ghost) boundary condition of
``tensorsph.wall_mirror.plane_walls``; ``x`` periodicity is exact through two
periodic images.  Geometry, binning and image helpers are imported from
``benchmarks/poiseuille/run.py`` (the single-layer Poiseuille case pool) --
nothing is duplicated.

Usage (one-click reproduction)
------------------------------
    PYTHONPATH=src:. python3 benchmarks/SPH-2D-TWO-LAYER-POISEUILLE/run.py

Exit status is non-zero when any gate fails.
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

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for extra in (REPO, REPO / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from benchmarks.poiseuille.run import bin_rows, build_fluid, periodic_images  # noqa: E402
from tensorsph.droplet_impact import Config, resolve_device, rhs  # noqa: E402
from tensorsph.wall_mirror import plane_walls  # noqa: E402

CASE_KEY = "SPH-2D-TWO-LAYER-POISEUILLE"
MISSION_ID = 34883
ROUND = 1
REL_TOL = 0.05

# Spec parameters (case.json).
G = 5000.0          # pressure gradient [Pa/m]
H = 0.1             # channel height [m]
H1 = 0.04           # interface height [m]
NU1 = 0.02          # bottom-layer kinematic viscosity [m2/s]
NU2 = 0.01          # top-layer kinematic viscosity [m2/s]
RHO0 = 1000.0       # both layers [kg/m3]
C0 = 20.0           # Tait sound speed [m/s]
GAMMA = 7.0
COLUMNS = 8         # periodic streamwise columns
T_END = 5.0         # [s]
RESOLUTIONS = (8, 12, 16)


# --------------------------------------------------------------------------- #
# Exact two-layer solution (evaluated at run time, zero transcription)
# --------------------------------------------------------------------------- #

def two_layer_constants(G: float, h1: float, H: float, nu1: float, nu2: float,
                        rho0: float) -> dict:
    """Closed-form constants of the steady two-layer Poiseuille profile."""
    mu1 = rho0 * nu1
    mu2 = rho0 * nu2
    a1 = ((G / (2.0 * mu2)) * (H ** 2 - h1 ** 2)
          + (G / (2.0 * mu1)) * h1 ** 2) / (h1 + (mu1 / mu2) * (H - h1))
    a2 = (mu1 / mu2) * a1
    b2 = (G / (2.0 * mu2)) * H ** 2 - a2 * H
    return {"mu1": mu1, "mu2": mu2, "A1": a1, "A2": a2, "B2": b2}


def exact_profile(y, G: float, h1: float, H: float, nu1: float, nu2: float,
                  rho0: float) -> np.ndarray:
    """Steady two-layer velocity ``u(y)`` (float64 numpy)."""
    c = two_layer_constants(G, h1, H, nu1, nu2, rho0)
    y = np.asarray(y, dtype=np.float64)
    ub = -(G / (2.0 * c["mu1"])) * y ** 2 + c["A1"] * y
    ut = -(G / (2.0 * c["mu2"])) * y ** 2 + c["A2"] * y + c["B2"]
    return np.where(y <= h1, ub, ut)


def verify_reference(G: float, h1: float, H: float, nu1: float, nu2: float,
                     rho0: float) -> dict:
    """Certify the closed form: ODE residual, both no-slip walls, and the two
    interface conditions (velocity and shear-stress continuity)."""
    c = two_layer_constants(G, h1, H, nu1, nu2, rho0)
    mu1, mu2 = c["mu1"], c["mu2"]
    A1, A2, B2 = c["A1"], c["A2"], c["B2"]

    def u1(y):
        return -(G / (2.0 * mu1)) * y ** 2 + A1 * y

    def u2(y):
        return -(G / (2.0 * mu2)) * y ** 2 + A2 * y + B2

    def du1(y):
        return -(G / mu1) * y + A1

    def du2(y):
        return -(G / mu2) * y + A2

    # ODE residual nu u_yy + g = 0 in each layer (g = G/rho0).
    g = G / rho0
    ode1 = abs(NU1 * 0.0 + (-G / mu1) * 0.0)  # u1_yy = -G/mu1 constant
    res1 = abs((-G / mu1) * NU1 + g)          # nu1 * u1_yy + g
    res2 = abs((-G / mu2) * NU2 + g)          # nu2 * u2_yy + g
    return {
        "A1": A1, "A2": A2, "B2": B2,
        "ode_residual_bottom": res1,
        "ode_residual_top": res2,
        "u_at_y0": float(u1(0.0)),
        "u_at_yH": float(u2(H)),
        "velocity_jump_at_interface": float(u1(h1) - u2(h1)),
        "shear_jump_at_interface": float(mu1 * du1(h1) - mu2 * du2(h1)),
        "u_interface": float(u1(h1)),
        "u_centre": float(u2(H / 2.0)),
        "pass": bool(max(res1, res2) < 1e-9
                     and abs(u1(0.0)) < 1e-12 and abs(u2(H)) < 1e-12
                     and abs(u1(h1) - u2(h1)) < 1e-12
                     and abs(mu1 * du1(h1) - mu2 * du2(h1)) < 1e-9),
    }


# --------------------------------------------------------------------------- #
# Geometry and time integration
# --------------------------------------------------------------------------- #

def build_two_layer(cfg: Config, height: float, length: float, h1: float,
                    nu1: float, nu2: float, device):
    """Fluid lattice with a per-particle material label (fixed at build time).

    Returns ``(pos, mass, nu_base)`` where ``nu_base`` has one entry per fluid
    particle: ``nu1`` for rows below the interface, ``nu2`` above.
    """
    pos, mass = build_fluid(cfg, height, length, device)
    y = pos[:, 1]
    nu_base = torch.where(y < h1,
                          torch.full_like(y, nu1),
                          torch.full_like(y, nu2))
    return pos, mass, nu_base


def run_case(resolution: int, t_end: float, device,
             average_fraction: float = 0.25, verbose: bool = False) -> dict:
    """Integrate the two-layer channel from rest; return the binned profile.

    Production WCSPH update with the per-particle viscosity field; the
    streamwise body force ``g = G/rho0`` (the pressure gradient) is added to
    the fluid acceleration, exactly as in the single-layer Poiseuille case.
    """
    dx = H / float(resolution)
    length = COLUMNS * dx
    cfg = Config(
        dx=dx,
        h_factor=1.3,
        rho0=RHO0,
        sound_speed=C0,
        gamma=GAMMA,
        gravity=0.0,            # the drive is applied along x by hand
        viscosity=NU1,          # largest nu -> conservative viscous dt limit
        dt=1.0e-4,
        steps=0,
        output_every=1000,
        pool_width=0.2,
        pool_depth=0.1,
        boundary="wall",
        wall_layers=3,
        wall_friction=1.0,      # full fluid-wall coupling (mirror ghosts u=0)
        fail_fast=False,
        device=str(device),
    )
    pos, mass, nu_base = build_two_layer(cfg, H, length, H1, NU1, NU2, device)
    n = int(pos.shape[0])
    vel = torch.zeros_like(pos)

    h = cfg.h_factor * dx
    support = 2.0 * h
    planes = [(0.0, +1), (H, -1)]
    body_force = G / RHO0
    dt_acoustic = 0.3 * h / cfg.sound_speed
    dt_viscous = 0.125 * h * h / NU1
    dt = min(dt_acoustic, dt_viscous)
    steps = int(round(t_end / dt))
    avg_from = t_end * (1.0 - average_fraction)

    acc_sum = torch.zeros_like(pos)
    samples = 0
    trace = []
    n_ghost = 0
    wall_clock = time.time()

    for step in range(steps):
        pos_ext = periodic_images(pos, length)
        vel_ext = torch.cat((vel, vel, vel), dim=0)
        mass_ext = torch.cat((mass, mass, mass), dim=0)
        # The material label is a property of the particle, so every periodic
        # image carries the same nu as its source.
        nu_field = torch.cat((nu_base, nu_base, nu_base), dim=0)

        ghost_pos, ghost_vel, ghost_mass = plane_walls(
            pos_ext, vel_ext, mass_ext, planes, support, slip="no_slip")
        n_ghost = int(ghost_pos.shape[0])

        _, _, acc = rhs(pos_ext, vel_ext, mass_ext, cfg,
                        wall=ghost_pos if n_ghost else None,
                        wall_vel=ghost_vel if n_ghost else None,
                        dt=dt, nu_field=nu_field)
        acc = acc[:n].clone()
        acc[:, 0] += body_force

        t = step * dt
        if t >= avg_from:
            acc_sum += vel
            samples += 1

        vel = vel + dt * acc
        pos = pos + dt * vel
        pos[:, 0] = torch.remainder(pos[:, 0], length)

        if step % max(1, steps // 10) == 0 or step == steps - 1:
            ux = vel[:, 0]
            trace.append({
                "t": float(t),
                "u_max": float(ux.max()),
                "max_mach": float(ux.abs().max()) / cfg.sound_speed,
                "wall_clock_s": float(time.time() - wall_clock),
            })
        if verbose and (step % max(1, steps // 10) == 0 or step == steps - 1):
            print(f"    [res {resolution}] step {step + 1}/{steps} "
                  f"t={t:.3f} s  u_max={float(vel[:, 0].max()):.4f}",
                  flush=True)

    u_mean = acc_sum / max(samples, 1)
    _rowidx, profile = bin_rows(pos, u_mean, H, dx)

    tail = [p for p in trace if p["t"] >= t_end * 0.9]
    drift = 0.0
    if len(tail) >= 2 and abs(tail[0]["u_max"]) > 0.0:
        drift = abs(tail[-1]["u_max"] - tail[0]["u_max"]) / abs(tail[0]["u_max"])

    return {
        "resolution_H_over_dx": resolution,
        "dx": dx,
        "dt": dt,
        "steps": steps,
        "n_fluid": n,
        "n_ghost": n_ghost,
        "n_averaged_samples": samples,
        "t_end": t_end,
        "steady_drift": drift,
        "wall_clock_s": float(time.time() - wall_clock),
        "trace": trace,
        "rows": profile,
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def _interp_u(rows: list[dict], y_target: float) -> float:
    """Linear interpolation of the row-mean profile to ``y_target``.

    The reference point values are defined at ``y = h1`` and ``y = H/2``, which
    do not in general coincide with a lattice row; comparing a row value against
    the exact value at a different ``y`` would charge the spatial offset to the
    discretisation.  Interpolating the measured profile to the target ``y`` is
    the fair comparison.
    """
    y = np.array([r["y"] for r in rows])
    u = np.array([r["u_mean"] for r in rows])
    return float(np.interp(y_target, y, u))


def evaluate(case: dict) -> dict:
    """Compare the measured profile with the exact two-layer solution."""
    rows = case["rows"]
    y = np.array([r["y"] for r in rows])
    u_num = np.array([r["u_mean"] for r in rows])
    u_ref = exact_profile(y, G, H1, H, NU1, NU2, RHO0)

    # Primary gate: L2 relative error over the interior 0.10 <= y/H <= 0.90.
    interior = (y >= 0.10 * H) & (y <= 0.90 * H)
    l2_rel = float(np.linalg.norm(u_num[interior] - u_ref[interior])
                   / np.linalg.norm(u_ref[interior]))
    # Row-RMS of relative errors over the same interior (Morris-case convention).
    rel = (u_num[interior] - u_ref[interior]) / u_ref[interior]
    rms_rel = float(np.sqrt(np.mean(rel ** 2)))

    u_int_num = _interp_u(rows, H1)
    u_centre_num = _interp_u(rows, H / 2.0)
    u_int_ref = float(exact_profile(np.array([H1]), G, H1, H, NU1, NU2, RHO0)[0])
    u_centre_ref = float(exact_profile(np.array([H / 2.0]), G, H1, H, NU1, NU2, RHO0)[0])

    return {
        "l2_rel_error_interior": l2_rel,
        "rms_rel_error_interior": rms_rel,
        "u_interface_measured": u_int_num,
        "u_interface_reference": u_int_ref,
        "u_interface_rel_error": abs(u_int_num - u_int_ref) / abs(u_int_ref),
        "u_centreline_measured": u_centre_num,
        "u_centreline_reference": u_centre_ref,
        "u_centreline_rel_error": abs(u_centre_num - u_centre_ref) / abs(u_centre_ref),
        "steady_drift": case["steady_drift"],
        "rows": rows,
    }


def decide(evals: list[dict]) -> tuple[str, dict]:
    """PASS iff every gate at the finest rung is within REL_TOL."""
    finest = evals[-1]
    gates = {
        "l2_rel_error_interior": finest["l2_rel_error_interior"] <= REL_TOL,
        "u_interface_rel_error": finest["u_interface_rel_error"] <= REL_TOL,
        "u_centreline_rel_error": finest["u_centreline_rel_error"] <= REL_TOL,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"
    return verdict, gates


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resolutions", type=int, nargs="+", default=list(RESOLUTIONS))
    ap.add_argument("--t-end", type=float, default=T_END)
    ap.add_argument("--json-out", type=str,
                    default=str(HERE / "out" / "results.json"))
    ap.add_argument("--quick", action="store_true",
                    help="single coarsest rung, short t_end (timing probe)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    device = resolve_device("cpu")
    ref_check = verify_reference(G, H1, H, NU1, NU2, RHO0)
    if not ref_check["pass"]:
        print("FATAL: reference self-check failed", file=sys.stderr)
        print(json.dumps(ref_check, indent=2), file=sys.stderr)
        return 3

    if args.quick:
        resolutions = [min(args.resolutions)]
        t_end = min(args.t_end, 0.5)
    else:
        resolutions = args.resolutions
        t_end = args.t_end

    cases, evals = [], []
    for res in resolutions:
        print(f"[{CASE_KEY}] running H/dx={res} t_end={t_end} s ...", flush=True)
        case = run_case(res, t_end, device, verbose=args.verbose)
        ev = evaluate(case)
        cases.append(case)
        evals.append(ev)
        print(f"    l2_rel={ev['l2_rel_error_interior']:.4f} "
              f"u_int_err={ev['u_interface_rel_error']:.4f} "
              f"u_cen_err={ev['u_centreline_rel_error']:.4f} "
              f"({case['wall_clock_s']:.1f} s wall)", flush=True)

    verdict, gates = decide(evals)

    # Convergence: L2 error must not grow with resolution.
    l2_series = [e["l2_rel_error_interior"] for e in evals]
    monotone = all(l2_series[i + 1] <= l2_series[i] * 1.05
                   for i in range(len(l2_series) - 1))

    results = {
        "case_key": CASE_KEY,
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": {"G": G, "H": H, "h1": H1, "nu1": NU1, "nu2": NU2,
                   "rho0": RHO0, "c0": C0, "gamma": GAMMA,
                   "columns": COLUMNS, "t_end": t_end,
                   "resolutions": resolutions},
        "reference": ref_check,
        "ladder": [
            {
                "resolution_H_over_dx": c["resolution_H_over_dx"],
                "dx": c["dx"], "dt": c["dt"], "steps": c["steps"],
                "n_fluid": c["n_fluid"], "n_ghost": c["n_ghost"],
                "n_averaged_samples": c["n_averaged_samples"],
                "wall_clock_s": c["wall_clock_s"],
                "steady_drift": c["steady_drift"],
                "l2_rel_error_interior": e["l2_rel_error_interior"],
                "rms_rel_error_interior": e["rms_rel_error_interior"],
                "u_interface_measured": e["u_interface_measured"],
                "u_interface_reference": e["u_interface_reference"],
                "u_interface_rel_error": e["u_interface_rel_error"],
                "u_centreline_measured": e["u_centreline_measured"],
                "u_centreline_reference": e["u_centreline_reference"],
                "u_centreline_rel_error": e["u_centreline_rel_error"],
                "rows": e["rows"],
            }
            for c, e in zip(cases, evals)
        ],
        "convergence_l2_non_increasing": monotone,
        "verdict": verdict,
        "gates": gates,
    }

    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{CASE_KEY}] wrote {out}")
    print(f"[{CASE_KEY}] verdict={verdict} gates={gates}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
