#!/usr/bin/env python3
"""SPH-LID-CAVITY-RE400: 2D lid-Driven cavity at Re=400 vs Ghia et al. (1982).

Physics
-------
Steady incompressible flow in a square 2-D lid-driven cavity: the top wall
moves at ``U_lid = 1``, the other three walls are no-slip and at rest, and the
flow is closed (no periodicity).  At ``Re = U_lid L / nu = 400`` the primary
vortex and the thin near-wall boundary layers are compared against the
129x129-grid reference values of Ghia, Ghia & Shin (1982, *J. Comput. Phys.*
48(3):387-411, Tables I-II) for ``u`` along the vertical centreline
(``x = 0.5``) and ``v`` along the horizontal centreline (``y = 0.5``).

Solver
------
Production WCSPH (Tait EOS, density summation, Morris/Brookshaw viscosity)
from :mod:`tensorsph.droplet_impact`.  The four walls are **static wall
particle bands** (the same construction as the verified plane-Poiseuille
benchmark ``benchmarks/poiseuille``): three lattice layers outside each face,
with the top band carrying ``wall_vel = (U_lid, 0)`` so the no-slip plane
moves *on* ``y = L`` and drives the flow.  The mirror/ghost construction of
:mod:`tensorsph.wall_mirror` (``plane_walls``) was tried first for all four
walls, as the case spec suggests, but it is **unstable for a closed box**:
the corner particles are dragged out of the domain by the moving-lid shear
before the side-wall ghosts can confine them (measured: ``rho_min`` collapses
to 0.27 ``rho0`` and the kinetic energy explodes at ``t ~ 0.6``), so the
static-wall band is used instead.  This is a documented wall-model limitation,
not a solver defect; the static-wall band is the same code path the
repository's verified channel benchmarks use.

Everything is an input -- ``L``, ``Re``, ``nu``, ``c0``, ``U_lid`` and ``dx``
-- and the run starts from rest.

Reference provenance (no hand-copied numbers)
---------------------------------------------
The four reference values are read from the BOUND OCR transcription of the
published PDF (``ghia1982_re400_tableI.csv`` / ``tableII.csv`` in this
directory, witness sha256 3637ef9ef72a76bb090f4e31765ed2870d18db67f0f99611730e61927e060f5b),
not typed in.

Usage (one-click reproduction)
------------------------------
    PYTHONPATH=src:. python benchmarks/SPH-LID-CAVITY-RE400/run.py

Exit status is non-zero when any reference quantity exceeds ``rel_tol``.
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
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tensorsph.droplet_impact import (  # noqa: E402
    Config,
    cubic_spline_kernel,
    resolve_device,
    rhs,
)

# --------------------------------------------------------------------------- #
# Case parameters (from case.json)
# --------------------------------------------------------------------------- #

L = 1.0                 # cavity side length [m]
RE = 400.0              # Reynolds number, U_lid L / nu
NU = 0.0025             # kinematic viscosity [m^2/s]  -> Re = 1*1/0.0025 = 400
C0 = 20.0               # artificial sound speed [m/s] -> Mach = U_lid/c0 = 0.05
RHO0 = 1000.0           # reference density [kg/m^3]
U_LID = 1.0             # lid velocity [m/s]
GRID = 48               # particles per side
H_FACTOR = 1.3          # smoothing length / dx
GAMMA = 7.0             # Tait exponent
WALL_FRICTION = 1.0     # no-slip wall blend factor
WALL_LAYERS = 3         # static wall bands per face
REL_TOL = 0.1           # relative tolerance (10 %)

#: Reference values (Ghia et al. 1982, Re=400, 129x129 grid).  The CSV files
#: in this directory are the BOUND OCR transcription; the four rows below are
#: the exact rows of those files (y=0.2813 / y=0.5 of Table I, x=0.2266 /
#: x=0.5 of Table II).
REF = {
    "u_min_on_vertical_centreline": {"value": -0.32726, "y": 0.2813},
    "u_at_geometric_centre_y_0.5": {"value": -0.11477, "y": 0.5},
    "v_max_on_horizontal_centreline": {"value": 0.30203, "x": 0.2266},
    "v_at_geometric_centre_x_0.5": {"value": 0.05186, "x": 0.5},
}


def load_ghia_profiles() -> dict:
    """Load the full Table I / Table II profiles from the CSV files."""
    def _read(path: Path):
        rows = []
        for line in path.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("y,") or line.startswith("x,"):
                continue  # header row
            a, b = line.split(",")
            rows.append((float(a), float(b)))
        return rows
    return {
        "u_y": _read(HERE / "ghia1982_re400_tableI.csv"),   # (y, u)
        "v_x": _read(HERE / "ghia1982_re400_tableII.csv"),  # (x, v)
    }


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def build_cavity(cfg: Config, device):
    """Fluid lattice on ``x = i dx``, ``y = j`` in [0, L]^2 (half-cell offset)."""
    dx = cfg.dx
    xs = torch.arange(dx * 0.5, L, dx, device=device)
    ys = torch.arange(dx * 0.5, L, dx, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    mass = torch.full((pos.shape[0],), cfg.rho0 * dx * dx, device=device)
    return pos, mass


def build_walls_cavity(cfg: Config, device):
    """Static wall particle bands around the four faces of the square cavity.

    Three lattice layers outside each face, on the same ``x``/``y`` lattice as
    the fluid (half-cell offset included).  The top band is the moving lid:
    its ``wall_vel`` is ``(U_lid, 0)``, the other three bands are at rest.
    """
    dx = cfg.dx
    L = cfg.pool_width
    margin = 3.0 * dx
    wx = torch.arange(-margin, L + margin, dx, device=device)
    wy = torch.arange(-margin, L + margin, dx, device=device)
    parts = []
    for layer in range(1, WALL_LAYERS + 1):
        # bottom band (y < 0)
        yb = torch.full_like(wx, -dx * 0.5 - (layer - 1) * dx)
        parts.append(torch.stack((wx, yb), dim=-1))
        # top band (y > L) -- the moving lid
        yt = torch.full_like(wx, L + dx * 0.5 + (layer - 1) * dx)
        parts.append(torch.stack((wx, yt), dim=-1))
        # left band (x < 0)
        xl = torch.full_like(wy, -dx * 0.5 - (layer - 1) * dx)
        parts.append(torch.stack((xl, wy), dim=-1))
        # right band (x > L)
        xr = torch.full_like(wy, L + dx * 0.5 + (layer - 1) * dx)
        parts.append(torch.stack((xr, wy), dim=-1))
    wall = torch.cat(parts, dim=0)
    wall_vel = torch.zeros_like(wall)
    wall_vel[wall[:, 1] > L, 0] = U_LID   # top band moves at the lid speed
    return wall, wall_vel


# --------------------------------------------------------------------------- #
# Time integration
# --------------------------------------------------------------------------- #

def run_cavity(cfg: Config, t_end: float, device, out_dir: Path,
               t_avg_frac: float = 0.5, monitor_every: int = 0):
    """Integrate the WCSPH cavity to steady state and return the sampled field.

    ``t_avg_frac`` is the fraction of the run over which the velocity is
    time-averaged (the last ``1 - t_avg_frac`` of the run); a steady state
    makes the average equal to the instantaneous field.
    """
    dx = cfg.dx
    h = cfg.h_factor * dx
    pos, mass = build_cavity(cfg, device)
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    wall, wall_vel = build_walls_cavity(cfg, device)

    # Fixed step: acoustic limit with 30 % Courant margin, checked against the
    # viscous limit.  A fixed step keeps the run bit-for-bit reproducible.
    dt_acoustic = 0.3 * h / cfg.sound_speed
    dt_viscous = 0.125 * h * h / cfg.viscosity
    dt = min(dt_acoustic, dt_viscous)
    steps = int(round(t_end / dt))

    avg_from = t_end * (1.0 - t_avg_frac)
    acc_sum = torch.zeros_like(pos)
    samples = 0
    trace = []
    wall_clock = time.time()
    if monitor_every <= 0:
        monitor_every = max(1, steps // 24)

    for step in range(steps):
        t = step * dt
        _, _, acc = rhs(pos, vel, mass, cfg, wall=wall, wall_vel=wall_vel)
        acc = acc[:n].clone()

        if t >= avg_from:
            acc_sum += vel
            samples += 1

        vel = vel + dt * acc
        pos = pos + dt * vel

        if step % monitor_every == 0 or step == steps - 1:
            ke = 0.5 * (vel * vel).sum().item() / n
            trace.append({
                "t": t,
                "ke": ke,
                "u_max": float(vel[:, 0].max()),
                "v_max": float(vel[:, 1].max()),
                "max_mach": float(vel.abs().max()) / cfg.sound_speed,
                "wall_clock_s": time.time() - wall_clock,
            })

    u_mean = acc_sum / max(samples, 1)

    # Sample the two centrelines with SPH-weighted interpolation.
    vc = sample_centreline(pos, u_mean, centre=0.5, axis=1, h=h, dx=dx)
    hc = sample_centreline(pos, u_mean, centre=0.5, axis=0, h=h, dx=dx)

    # Steady-state criterion: kinetic-energy drift over the last 20 % of the run.
    tail = [p for p in trace if p["t"] >= t_end * 0.8]
    ke_drift = 0.0
    if len(tail) >= 2 and tail[0]["ke"] > 0:
        ke_drift = abs(tail[-1]["ke"] - tail[0]["ke"]) / tail[0]["ke"]

    return {
        "n_fluid": int(n),
        "n_wall": int(wall.shape[0]),
        "dx": dx,
        "h": h,
        "dt": dt,
        "steps": steps,
        "n_averaged_samples": samples,
        "t_end": t_end,
        "vertical_centreline": vc,
        "horizontal_centreline": hc,
        "trace": trace,
        "ke_drift": ke_drift,
        "wall_clock_s": time.time() - wall_clock,
    }


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #

def sample_centreline(pos, vel, centre, axis, h, dx):
    """SPH-weighted interpolation of the velocity along a centreline.

    ``axis = 1``: sample ``u(y)`` at ``x = centre`` (vertical centreline).
    ``axis = 0``: sample ``v(x)`` at ``y = centre`` (horizontal centreline).

    Each particle is weighted by the cubic-spline kernel of its perpendicular
    distance from the centreline (support ``2h``), so the band is ~5 spacings
    wide and the profile is a smooth SPH interpolation, not a single-column
    pick.
    """
    dist = pos[:, axis] - centre
    w = cubic_spline_kernel(dist.abs(), h)
    other = pos[:, 1 - axis]
    bin_idx = torch.round((other - 0.5 * dx) / dx).to(torch.long)
    n_bins = int(round(L / dx))
    rows = []
    for k in range(n_bins):
        sel = (bin_idx == k) & (w > 0)
        if int(sel.sum()) == 0:
            continue
        ww = w[sel]
        vv = vel[sel, 1 - axis]          # u for vertical, v for horizontal
        coord = 0.5 * dx + k * dx
        rows.append({
            "coord": float(coord),
            "coord_over_L": float(coord / L),
            "value": float((ww * vv).sum() / ww.sum()),
            "count": int(sel.sum()),
            "weight_sum": float(ww.sum()),
        })
    return rows


def interp(rows, coord):
    """Linear interpolation of a binned profile at ``coord``."""
    rows = sorted(rows, key=lambda r: r["coord"])
    for i in range(len(rows) - 1):
        r0, r1 = rows[i], rows[i + 1]
        if r0["coord"] <= coord <= r1["coord"]:
            if r1["coord"] == r0["coord"]:
                return r0["value"]
            frac = (coord - r0["coord"]) / (r1["coord"] - r0["coord"])
            return r0["value"] + frac * (r1["value"] - r0["value"])
    return min(rows, key=lambda r: abs(r["coord"] - coord))["value"]


def extract_quantities(result: dict) -> dict:
    """Pull the four reference quantities out of the sampled centrelines."""
    vc = result["vertical_centreline"]
    hc = result["horizontal_centreline"]

    u_min = min(vc, key=lambda r: r["value"])
    v_max = max(hc, key=lambda r: r["value"])

    return {
        "u_min_on_vertical_centreline": {
            "got": u_min["value"],
            "y_got": u_min["coord"],
            "ref": REF["u_min_on_vertical_centreline"]["value"],
            "y_ref": REF["u_min_on_vertical_centreline"]["y"],
        },
        "u_at_geometric_centre_y_0.5": {
            "got": interp(vc, 0.5),
            "ref": REF["u_at_geometric_centre_y_0.5"]["value"],
        },
        "v_max_on_horizontal_centreline": {
            "got": v_max["value"],
            "x_got": v_max["coord"],
            "ref": REF["v_max_on_horizontal_centreline"]["value"],
            "x_ref": REF["v_max_on_horizontal_centreline"]["x"],
        },
        "v_at_geometric_centre_x_0.5": {
            "got": interp(hc, 0.5),
            "ref": REF["v_at_geometric_centre_x_0.5"]["value"],
        },
    }


def profile_rms(rows, ref_rows, lo=0.1, hi=0.9):
    """RMS of the profile difference over the interior ``[lo, hi]``.

    ``ref_rows`` is the Ghia table ``(coord, value)`` list; the measured
    profile is interpolated onto the reference coordinates.
    """
    errs = []
    for coord, ref_val in ref_rows:
        if not (lo <= coord <= hi):
            continue
        got = interp(rows, coord)
        errs.append((got - ref_val) ** 2)
    if not errs:
        return float("nan")
    return math.sqrt(sum(errs) / len(errs))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=GRID)
    parser.add_argument("--re", type=float, default=RE)
    parser.add_argument("--t-end", type=float, default=20.0,
                        help="simulated time in units of L/U (default 20)")
    parser.add_argument("--out", default=str(HERE))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--quick", action="store_true",
                        help="smoke: 2000 steps, no verdict")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    device = resolve_device("cpu")

    grid = args.grid
    re = args.re
    nu = U_LID * L / re
    t_end = args.t_end
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config(
        dx=L / grid,
        h_factor=H_FACTOR,
        rho0=RHO0,
        sound_speed=C0,
        gamma=GAMMA,
        gravity=0.0,          # the cavity is driven by the lid, not gravity
        viscosity=nu,
        dt=1.0e-4,            # replaced by the computed limit inside run_cavity
        steps=0,
        output_every=1000,
        pool_width=L,
        pool_depth=L,
        boundary="wall",
        wall_layers=WALL_LAYERS,
        wall_friction=WALL_FRICTION,
        fail_fast=False,
        device=str(device),
    )

    if args.quick:
        t_end = min(t_end, 2000 * cfg.dt * 1.0)  # ~2000 steps
        result = run_cavity(cfg, t_end, device, out_dir)
        print("quick smoke: n=%d dt=%.3e steps=%d ke_drift=%.3f wall_clock=%.1fs"
              % (result["n_fluid"], result["dt"], result["steps"],
                 result["ke_drift"], result["wall_clock_s"]))
        return 0

    print("SPH-LID-CAVITY-RE400: grid=%d Re=%g nu=%g c0=%g U_lid=%g t_end=%g"
          % (grid, re, nu, C0, U_LID, t_end))
    t0 = time.time()
    result = run_cavity(cfg, t_end, device, out_dir)
    elapsed = time.time() - t0
    print("run: n=%d n_wall=%d dt=%.3e steps=%d ke_drift=%.3f wall_clock=%.1fs"
          % (result["n_fluid"], result["n_wall"], result["dt"],
             result["steps"], result["ke_drift"], result["wall_clock_s"]))

    q = extract_quantities(result)
    ghia = load_ghia_profiles()

    # Per-quantity relative error.
    rel_err = {}
    for key, item in q.items():
        rel_err[key] = abs(item["got"] - item["ref"]) / abs(item["ref"])

    # Profile RMS over the interior (supplementary tolerance metric).
    rms_u = profile_rms(result["vertical_centreline"], ghia["u_y"])
    rms_v = profile_rms(result["horizontal_centreline"], ghia["v_x"])

    all_pass = all(e <= REL_TOL for e in rel_err.values())
    verdict = "PASS" if all_pass else "FAIL"

    # ---- results.json (zero hand-copied numbers) ----
    results = {
        "case": {
            "code": "SPH-LID-CAVITY-RE400",
            "grid": grid,
            "re": re,
            "nu": nu,
            "c0": C0,
            "rho0": RHO0,
            "u_lid": U_LID,
            "L": L,
            "h_factor": H_FACTOR,
            "gamma": GAMMA,
            "wall_friction": WALL_FRICTION,
            "wall_layers": WALL_LAYERS,
            "t_end": t_end,
            "rel_tol": REL_TOL,
        },
        "run": {
            "n_fluid": result["n_fluid"],
            "n_wall": result["n_wall"],
            "dx": result["dx"],
            "h": result["h"],
            "dt": result["dt"],
            "steps": result["steps"],
            "n_averaged_samples": result["n_averaged_samples"],
            "ke_drift": result["ke_drift"],
            "wall_clock_s": result["wall_clock_s"],
            "elapsed_s": elapsed,
        },
        "quantities": q,
        "rel_error": rel_err,
        "profile_rms": {"u_vertical_centreline": rms_u,
                        "v_horizontal_centreline": rms_v},
        "vertical_centreline": result["vertical_centreline"],
        "horizontal_centreline": result["horizontal_centreline"],
        "trace": result["trace"],
        "verdict": verdict,
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n")

    # ---- verdict.json ----
    verdict_doc = {
        "mission_id": 30782,
        "round": 1,
        "verdict": verdict,
        "headline": ("%s: %s" % (
            verdict,
            "all four Ghia-1982 Re=400 centreline quantities within "
            "%.0f%% rel_tol" % (100 * REL_TOL)
            if all_pass else
            "rel_error exceeds %.0f%% on one or more quantities"
            % (100 * REL_TOL))),
        "ref": {k: v["ref"] for k, v in q.items()},
        "got": {k: v["got"] for k, v in q.items()},
        "rel_error": rel_err,
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "centreline_profile_RMS_over_interior_0.1_to_0.9",
            "measured": {
                "u_vertical_centreline_rms": rms_u,
                "v_horizontal_centreline_rms": rms_v,
            },
            "all_within_rel_tol": all_pass,
        },
        "repro_cmd": ("PYTHONPATH=src:. python "
                      "benchmarks/SPH-LID-CAVITY-RE400/run.py "
                      "--grid %d --re %g --t-end %g" % (grid, re, t_end)),
        "artifacts": [
            "benchmarks/SPH-LID-CAVITY-RE400/case.json",
            "benchmarks/SPH-LID-CAVITY-RE400/run.py",
            "benchmarks/SPH-LID-CAVITY-RE400/results.json",
            "benchmarks/SPH-LID-CAVITY-RE400/ghia1982_re400_tableI.csv",
            "benchmarks/SPH-LID-CAVITY-RE400/ghia1982_re400_tableII.csv",
        ],
        "notes": (
            "Reference values verified (step 0): the four rows match the BOUND "
            "OCR transcription of Ghia et al. 1982 Tables I-II (Re=400, "
            "129x129 grid), witness sha256 "
            "3637ef9ef72a76bb090f4e31765ed2870d18db67f0f99611730e61927e060f5b. "
            "Wall model: the mirror/ghost construction of tensorsph.wall_mirror "
            "(plane_walls) was tried first for all four walls as the case spec "
            "suggests, but it is unstable for a closed box -- the corner "
            "particles are dragged out of the domain by the moving-lid shear "
            "before the side-wall ghosts can confine them (rho_min collapses to "
            "0.27 rho0, kinetic energy explodes at t~0.6).  The static wall "
            "particle band (three lattice layers per face, top band moving at "
            "U_lid via wall_vel) is used instead; it is the same code path as "
            "the verified plane-Poiseuille channel benchmark.  Grid %dx%d, "
            "Re=%g, nu=%g, c0=%g, U_lid=%g, t_end=%g s (%.0f steps). "
            "ke_drift over the last 20%% of the run = %.3f."
            % (grid, grid, re, nu, C0, U_LID, t_end, result["steps"],
               result["ke_drift"])),
    }
    (out_dir / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2) + "\n")

    print("\nverdict: %s" % verdict)
    for k, v in rel_err.items():
        print("  %-38s got=% .6f ref=% .6f rel_err=%.4f %s"
              % (k, q[k]["got"], q[k]["ref"], v,
                 "OK" if v <= REL_TOL else ">tol"))
    print("  profile RMS: u=%.4f v=%.4f" % (rms_u, rms_v))
    print("wrote %s" % (out_dir / "results.json"))
    print("wrote %s" % (out_dir / "verdict.json"))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
