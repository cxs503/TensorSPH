#!/usr/bin/env python3
"""SPH-HEAT-GAUSSIAN one-click reproduction (mission 34953, round 1).

Solves the 1-D heat equation

    u_t = kappa u_xx,   u(x,0) = exp(-x^2 / (2 s0^2)),   x in [-1, 1]

with the *production* SPH thermal-diffusion operator (Cleary & Monaghan
1999, J. Comput. Phys. 148:227) of ``tensorsph.ice_thermal.sph_thermal``
on a fixed 1-D lattice with periodic ends.  Nothing is re-implemented:

* the dense O(N^2) pair operator ``conduction_rhs`` (frozen
  ``pair_geometry``, repo-standard 3x-extended periodic copy) is the
  reference discretisation;
* the O(N) lattice stencil ``tensorsph.heat_conduction.stencil_rhs`` is
  the repo's proven fast path for that same operator -- on a uniform
  lattice the M4 kernel at h = 1.3 dx collapses *exactly* to the 5-point
  stencil (``tensorsph.heat_conduction`` docstring), and
  ``stencil_vs_dense`` re-asserts round-off agreement inside this run;
* the lattice calibration factor ``lattice_diffusion_factor`` is applied
  exactly as ``run_stefan_sph`` does (raw, uncalibrated run reported as a
  sensitivity point so the size of the correction stays on the record).

Reference (closed form, evaluated here -- never transcribed):

    u(x,t) = s0 / sqrt(s0^2 + 2 kappa t) * exp(-x^2 / (2 (s0^2 + 2 kappa t)))
    <x^2>(t) = s0^2 + 2 kappa t          (global invariant)
    u(0,t)  = s0 / sqrt(s0^2 + 2 kappa t)

Conductivity mapping: the SPH operator computes dT/dt with
alpha = k_cond / (rho cp); we set k_cond = kappa * rho0 * cp so that
alpha = kappa exactly.

Usage (from the repo root):
    PYTHONPATH=src:. python3 benchmarks/SPH-HEAT-GAUSSIAN/run.py --grid 128 --t-end 2.0

Writes results.json (and verdict.json when --judge) next to this file.
Exit status is non-zero when any reference quantity exceeds rel_tol.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.heat_conduction import (lattice_stencil,  # noqa: E402
                                       lattice_symbol_ratio, stencil_rhs,
                                       stencil_vs_dense)
from tensorsph.ice_thermal.sph_thermal import (  # noqa: E402
    conduction_rhs, lattice_diffusion_factor, pair_geometry)

DTYPE = torch.float64
MISSION_ID = 34953
ROUND = 1
REL_TOL = 0.02
H_FACTOR = 1.3
ETA_FACTOR = 0.01


# ------------------------------------------------------------------ reference
def gaussian_exact(x, t, s0, kappa):
    """Closed-form solution u(x,t) and its variance s0^2 + 2 kappa t."""
    x = torch.as_tensor(x, dtype=DTYPE)
    var = float(s0) ** 2 + 2.0 * float(kappa) * float(t)
    u = (float(s0) / math.sqrt(var)) * torch.exp(-x ** 2 / (2.0 * var))
    return u, var


def quadrature_variance(x, u, dx):
    """Independent cross-check of <x^2> by midpoint quadrature."""
    x = torch.as_tensor(x, dtype=DTYPE)
    u = torch.as_tensor(u, dtype=DTYPE)
    return float((x ** 2 * u).sum() * dx / (u.sum() * dx))


# ------------------------------------------------------------------- SPH setup
def build_system(n, L, s0, kappa, rho0, cp, h_factor=H_FACTOR,
                 eta_factor=ETA_FACTOR):
    """Fixed 1-D lattice + SPH conduction operator (periodic ends).

    Returns (x, dx, h, rhs, lam_max).  ``rhs`` is the dense Cleary-Monaghan
    operator written through the repo's O(N) lattice stencil (identical to
    round-off, asserted by ``stencil_vs_dense`` in ``main``); ``lam_max`` is
    the spectral radius of that circulant operator, from its analytic
    eigenvalues (no matrix build).
    """
    dx = L / n
    x = -L / 2 + (torch.arange(n, dtype=DTYPE) + 0.5) * dx
    h = h_factor * dx
    stencil = lattice_stencil(dx, h, eta_factor)
    k_cond = kappa * rho0 * cp          # so that alpha = k/(rho cp) = kappa

    def rhs(t):
        return k_cond * stencil_rhs(t, stencil, rho=rho0, ends="periodic")

    lam_max = 0.0
    for j in range(n):
        th = 2.0 * math.pi * j / n
        val = (4.0 / rho0) * sum(a * (1.0 - math.cos(m * th))
                                 for m, a in stencil)
        lam_max = max(lam_max, abs(k_cond * val))
    return x, dx, h, rhs, lam_max


def dense_rhs_once(n, L, s0, kappa, rho0, cp, h_factor=H_FACTOR,
                   eta_factor=ETA_FACTOR):
    """One dense O(N^2) ``conduction_rhs`` evaluation on the 3x-extended
    periodic copy (repo pattern) -- the reference discretisation."""
    dx = L / n
    x = -L / 2 + (torch.arange(n, dtype=DTYPE) + 0.5) * dx
    pos_ext = torch.cat([x - L, x, x + L])
    k_ext = torch.full((3 * n,), kappa * rho0 * cp, dtype=DTYPE)
    v_ext = torch.full((3 * n,), dx, dtype=DTYPE)
    rho = torch.full((3 * n,), rho0, dtype=DTYPE)
    h = h_factor * dx
    fv_ext = pair_geometry(pos_ext, v_ext, h, eta_factor)
    t0 = torch.exp(-x ** 2 / (2.0 * s0 ** 2))
    t_ext = torch.cat([t0, t0, t0])
    return conduction_rhs(t_ext, k_ext, v_ext, rho, pos_ext, h, eta_factor,
                          fv=fv_ext)[n:2 * n]


def rk4(rhs, t, dt):
    k1 = rhs(t)
    k2 = rhs(t + 0.5 * dt * k1)
    k3 = rhs(t + 0.5 * dt * k2)
    k4 = rhs(t + dt * k3)
    return t + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def measure(x, t):
    """Discrete variance <x^2> = sum x^2 u / sum u and the peak value."""
    t = torch.as_tensor(t, dtype=DTYPE)
    x = torch.as_tensor(x, dtype=DTYPE)
    mass = float(t.sum())
    var = float((x ** 2 * t).sum() / t.sum())
    peak = float(t.max())
    return var, peak, mass


def run_case(n, t_end, s0, kappa, rho0, cp, n_steps, calibrate=True,
             factor=1.0, seed_note=""):
    """Integrate to t_end with RK4; snapshot exactly at t = t_end/2 and t_end."""
    x, dx, h, rhs, lam = build_system(n, 2.0, s0, kappa, rho0, cp)
    dt = t_end / n_steps
    z = lam * dt
    if z >= 2.0:
        raise RuntimeError(f"RK4 unstable: |lambda| dt = {z:.3f} >= 2.0")
    if calibrate:
        base = rhs
        rhs = lambda t: base(t) / factor  # noqa: E731
    t = torch.exp(-x ** 2 / (2.0 * s0 ** 2))
    _, _, mass0 = measure(x, t)
    half = n_steps // 2
    snap = {}
    for step in range(1, n_steps + 1):
        t = rk4(rhs, t, dt)
        if step == half or step == n_steps:
            var, peak, mass = measure(x, t)
            tt = step * dt
            u_ex, var_ex = gaussian_exact(x, tt, s0, kappa)
            peak_ex = float(s0 / math.sqrt(var_ex))
            snap[f"t_{tt:.1f}"] = {
                "t": tt,
                "variance": var,
                "peak": peak,
                "mass": mass,
                "mass_drift": (mass - mass0) / mass0,
                "variance_exact": var_ex,
                "peak_exact": peak_ex,
                "variance_rel_error": abs(var - var_ex) / var_ex,
                "peak_rel_error": abs(peak - peak_ex) / peak_ex,
                "profile_l2_rel": float(
                    ((t - u_ex).norm() / u_ex.norm()).item()),
            }
    return {
        "n": n, "dx": float(dx), "h": float(h), "n_steps": n_steps,
        "dt": dt, "spectral_radius": lam, "z_max": z,
        "calibrated": bool(calibrate), "note": seed_note,
        "snapshots": snap,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--t-end", type=float, default=2.0)
    ap.add_argument("--s0", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=0.01)
    ap.add_argument("--rho0", type=float, default=1000.0)
    ap.add_argument("--cp", type=float, default=1.0)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--raw", action="store_true",
                    help="skip the lattice calibration (sensitivity run)")
    ap.add_argument("--judge", action="store_true",
                    help="write verdict.json and set the exit code")
    ap.add_argument("--out", type=str, default=str(HERE / "results.json"))
    args = ap.parse_args()

    t0 = time.time()
    # --- operator identity: fast stencil path == dense SPH operator ---
    svd = stencil_vs_dense(dx=2.0 / args.grid, h_factor=H_FACTOR,
                           eta_factor=ETA_FACTOR, n=args.grid)
    # one dense O(N^2) evaluation on the exact IC, compared with the stencil
    dense0 = dense_rhs_once(args.grid, 2.0, args.s0, args.kappa,
                            args.rho0, args.cp)
    x0, dx0, h0, rhs0, _ = build_system(args.grid, 2.0, args.s0, args.kappa,
                                        args.rho0, args.cp)
    t_ic = torch.exp(-x0 ** 2 / (2.0 * args.s0 ** 2))
    dense_vs_stencil = float((dense0 - rhs0(t_ic)).abs().max())
    # --- lattice calibration (production practice of run_stefan_sph) ---
    factor, scatter = lattice_diffusion_factor(n=256, h_factor=H_FACTOR,
                                                eta_factor=ETA_FACTOR)
    # mode-dependent dispersion at the Gaussian's dominant wavenumber 1/s0
    ratio_dom = lattice_symbol_ratio(1.0 / args.s0, 2.0 / args.grid,
                                     H_FACTOR * 2.0 / args.grid, ETA_FACTOR)
    # --- reference values, evaluated (never transcribed) ---
    ref = {}
    for tag, tt in (("t_1.0", 1.0), ("t_2.0", 2.0)):
        _, var_ex = gaussian_exact(torch.tensor(0.0), tt, args.s0, args.kappa)
        peak_ex = args.s0 / math.sqrt(var_ex)
        ref[f"variance_at_{tag}"] = var_ex
        ref[f"peak_at_{tag}"] = peak_ex
    # quadrature cross-check of the closed-form variance (spec: < 1e-4)
    xq = torch.linspace(-1.0, 1.0, 20001, dtype=DTYPE)
    uq, _ = gaussian_exact(xq, 1.0, args.s0, args.kappa)
    quad_var = quadrature_variance(xq, uq, 2.0 / 20000)
    quad_check = abs(quad_var - ref["variance_at_t_1.0"]) / ref["variance_at_t_1.0"]

    # --- main run (calibrated unless --raw) ---
    main_run = run_case(args.grid, args.t_end, args.s0, args.kappa,
                        args.rho0, args.cp, args.n_steps,
                        calibrate=not args.raw, factor=factor,
                        seed_note="raw operator" if args.raw else
                                  f"calibrated by lattice factor {factor:.6f}")
    # --- sensitivity runs ---
    sens = {}
    sens["grid_2x"] = run_case(2 * args.grid, args.t_end, args.s0, args.kappa,
                               args.rho0, args.cp, 4 * args.n_steps,
                               calibrate=not args.raw, factor=factor,
                               seed_note="resolution: 2x grid (4x steps, "
                                         "stability dt ~ dx^2)")
    sens["dt_half"] = run_case(args.grid, args.t_end, args.s0, args.kappa,
                               args.rho0, args.cp, 2 * args.n_steps,
                               calibrate=not args.raw, factor=factor,
                               seed_note="time step: dt/2")
    if not args.raw:
        sens["raw_operator"] = run_case(args.grid, args.t_end, args.s0,
                                        args.kappa, args.rho0, args.cp,
                                        args.n_steps, calibrate=False,
                                        factor=factor,
                                        seed_note="uncalibrated (raw) operator")

    got, rel_err = {}, {}
    for tag in ("t_1.0", "t_2.0"):
        s = main_run["snapshots"][tag]
        got[f"variance_at_{tag}"] = s["variance"]
        got[f"peak_at_{tag}"] = s["peak"]
        rel_err[f"variance_at_{tag}"] = s["variance_rel_error"]
        rel_err[f"peak_at_{tag}"] = s["peak_rel_error"]
    all_pass = all(v <= REL_TOL for v in rel_err.values())
    verdict = "PASS" if all_pass else "FAIL"

    results = {
        "code": "SPH-HEAT-GAUSSIAN",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "params": {
            "grid": args.grid, "t_end": args.t_end, "s0": args.s0,
            "kappa": args.kappa, "rho0": args.rho0, "cp": args.cp,
            "n_steps": args.n_steps, "h_factor": H_FACTOR,
            "eta_factor": ETA_FACTOR, "k_cond": args.kappa * args.rho0 * args.cp,
            "boundary": "periodic (stencil wrap; images at distance >= 1 "
                        "carry amplitude ~exp(-10) at t=2)",
            "integrator": "classical RK4",
        },
        "operator": {
            "stencil_vs_dense_max_abs": svd,
            "dense_vs_stencil_on_IC_max_abs": dense_vs_stencil,
            "lattice_diffusion_factor": factor,
            "lattice_diffusion_scatter": scatter,
            "symbol_ratio_at_k_1_over_s0": ratio_dom,
        },
        "ref": ref,
        "ref_quadrature_check": {
            "variance_at_t_1.0_quadrature": quad_var,
            "rel_diff_vs_closed_form": quad_check,
        },
        "got": got,
        "rel_error": rel_err,
        "tolerance": {"rel_tol": REL_TOL, "applied_to": "all four quantities"},
        "main_run": main_run,
        "sensitivity": sens,
        "wall_time_s": time.time() - t0,
        "repro_cmd": ("PYTHONPATH=src:. python3 "
                      "benchmarks/SPH-HEAT-GAUSSIAN/run.py --grid 128 --t-end 2.0"),
    }
    out = Path(args.out)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in
                      ("verdict", "ref", "got", "rel_error", "wall_time_s")},
                     indent=2))
    if args.judge:
        v = {
            "mission_id": MISSION_ID,
            "round": ROUND,
            "verdict": verdict,
            "ref": ref,
            "got": got,
            "rel_error": rel_err,
            "tolerance": {"rel_tol": REL_TOL,
                          "quantity": "variance_at_t_1.0",
                          "applied_to": "all four reference quantities"},
            "repro_cmd": results["repro_cmd"],
            "artifacts": [
                "benchmarks/SPH-HEAT-GAUSSIAN/case.json",
                "benchmarks/SPH-HEAT-GAUSSIAN/run.py",
                "benchmarks/SPH-HEAT-GAUSSIAN/results.json",
                "benchmarks/SPH-HEAT-GAUSSIAN/figure_profiles.png",
                "benchmarks/SPH-HEAT-GAUSSIAN/figure_variance.png",
            ],
            "notes": (
                f"SPH conduction operator (Cleary-Monaghan 1999) on fixed "
                f"lattice, periodic ends, RK4. Lattice calibration factor "
                f"{factor:.5f} (scatter {scatter:.2e}); raw operator "
                f"over-diffuses by ~{100*(factor-1):.1f}% at long wavelengths "
                f"(see sensitivity.raw_operator). Ref values evaluated from "
                f"closed form in run.py (quadrature cross-check "
                f"{quad_check:.1e})."),
        }
        (HERE / "verdict.json").write_text(json.dumps(v, indent=2))
        print(f"verdict: {verdict}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
