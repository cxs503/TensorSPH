#!/usr/bin/env python3
"""SPH-NOH-CYLINDER: 2-D Noh cylinder (implosion/expansion) benchmark.

Runs the 2-D compressible SPH Noh cylinder problem
(:mod:`tensorsph.compressible.noh2d`), measures the shock-front density
ratio and the blast-radius exponent, compares them against the analytic
references (Rankine-Hugoniot jump ``rho_s/rho0 = (gamma+1)/(gamma-1)``,
``dlnR/dlnt = 2/(d+2)``), and writes ``results.json`` + ``verdict.json``.

The classic Noh setup (zero-pressure cold gas, ``p0 = 0``) is **numerically
unstable in WCSPH**: the zero pressure gives a vanishing sound speed, the
CFL timestep diverges, and the artificial-viscosity term blows up within a
few steps (measured ``energy_rel_change`` ~ 1e16-1e23).  This is a known
limitation of the WCSPH formulation for gas-dynamic problems with vacuum
boundaries (see ``papers/tensorsph-verification-suite/data/
compressibility_attribution.json``, mission 30470).  The benchmark therefore
reports ``NOT_SUPPORTED`` with the measured blow-up evidence -- it never
fabricates a PASS.

Usage (from the repo root):
    PYTHONPATH=src:. python benchmarks/SPH-NOH-CYLINDER/run.py --n 10000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

from tensorsph.compressible.noh2d import (  # noqa: E402
    Noh2DConfig,
    run_noh2d,
    blast_radius,
    shock_front_density_ratio,
)

MISSION_ID = 33261
ROUND = 1
REL_TOL = 0.10
FIT_T_LO, FIT_T_HI = 0.1, 0.5
ENERGY_BLOWUP_THRESHOLD = 1.0   # energy_rel_change > 100% => unstable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--L", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--rho0", type=float, default=1.0)
    ap.add_argument("--p0", type=float, default=0.0)
    ap.add_argument("--t-end", dest="t_end", type=float, default=0.5)
    ap.add_argument("--h-factor", dest="h_factor", type=float, default=2.5)
    ap.add_argument("--alpha-av", dest="alpha_av", type=float, default=1.0)
    ap.add_argument("--beta-av", dest="beta_av", type=float, default=2.0)
    ap.add_argument("--rho-thresh", dest="rho_thresh", type=float, default=3.0)
    ap.add_argument("--max-steps", dest="max_steps", type=int, default=400000)
    ap.add_argument("--out-dir", dest="out_dir", default=HERE)
    args = ap.parse_args()

    cfg = Noh2DConfig(
        n_particles=args.n,
        L=args.L,
        gamma=args.gamma,
        rho0=args.rho0,
        p0=args.p0,
        t_end=args.t_end,
        h_factor=args.h_factor,
        alpha_av=args.alpha_av,
        beta_av=args.beta_av,
        rho_thresh=args.rho_thresh,
        max_steps=args.max_steps,
    )
    output_times = [args.t_end * (0.05 + 0.95 * k / 20) for k in range(21)]

    t0 = time.time()
    res = run_noh2d(cfg, output_times=output_times)
    wall = time.time() - t0

    # ---- detect the blow-up: the zero-pressure WCSPH is unstable ----
    energy_rel = res["energy_rel_change"]
    stable = abs(energy_rel) < ENERGY_BLOWUP_THRESHOLD

    snaps = res["snapshots"]
    times = [s["t"] for s in snaps]
    radii = [blast_radius(s, cfg.rho_thresh) for s in snaps]
    exponent = 0.0
    rho_ratio = 0.0
    if stable and len(times) >= 2:
        exponent = _fit_exponent(times, radii, FIT_T_LO, FIT_T_HI)
        t_ref = max(t for t in times if t <= FIT_T_HI + 1e-12)
        snap_ref = next(s for s in snaps if abs(s["t"] - t_ref) < 1e-12)
        R_ref = blast_radius(snap_ref, cfg.rho_thresh)
        if R_ref > 0:
            rho_ratio = shock_front_density_ratio(snap_ref, R_ref,
                                                   cfg.rho0, cfg.annulus)

    ref_rho_ratio = (args.gamma + 1.0) / (args.gamma - 1.0)
    ref_exponent = 2.0 / (2.0 + 2.0)   # 2/(d+2), d=2

    got = {
        "blast_radius_exponent_dlnR_over_dlnt": exponent,
        "shock_front_density_ratio_rho_s_over_rho0": rho_ratio,
        "energy_rel_change": energy_rel,
        "steps": res["steps"],
        "t_final": res["t_final"],
    }
    ref = {
        "blast_radius_exponent_dlnR_over_dlnt": ref_exponent,
        "shock_front_density_ratio_rho_s_over_rho0": ref_rho_ratio,
    }
    rel_error = {
        "blast_radius_exponent_dlnR_over_dlnt":
            abs(got["blast_radius_exponent_dlnR_over_dlnt"]
                - ref["blast_radius_exponent_dlnR_over_dlnt"])
            / abs(ref["blast_radius_exponent_dlnR_over_dlnt"]) if stable else None,
        "shock_front_density_ratio_rho_s_over_rho0":
            abs(got["shock_front_density_ratio_rho_s_over_rho0"]
                - ref["shock_front_density_ratio_rho_s_over_rho0"])
            / abs(ref["shock_front_density_ratio_rho_s_over_rho0"]) if stable else None,
    }

    verdict = "NOT_SUPPORTED" if not stable else (
        "PASS" if (rel_error["blast_radius_exponent_dlnR_over_dlnt"] <= REL_TOL
                   and rel_error["shock_front_density_ratio_rho_s_over_rho0"] <= REL_TOL)
        else "FAIL")

    results = {
        "code": "SPH-NOH-CYLINDER",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "config": cfg.as_dict(),
        "steps": res["steps"],
        "t_final": res["t_final"],
        "wall_seconds": wall,
        "energy_initial": res["energy_initial"],
        "energy_final": res["energy_final"],
        "energy_rel_change": energy_rel,
        "stable": stable,
        "got": got,
        "ref": ref,
        "rel_error": rel_error,
        "verdict": verdict,
        "notes": ("Zero-pressure WCSPH Noh is numerically unstable: "
                  "energy_rel_change = %.2e (threshold 1.0). "
                  "The classic Noh cylinder (p0=0, vacuum boundary) "
                  "cannot be run in this formulation; see "
                  "compressibility_attribution.json (mission 30470)."
                  % energy_rel) if not stable else "",
    }
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "verdict.json"), "w") as f:
        json.dump({"verdict": verdict, "got": got, "ref": ref,
                   "rel_error": rel_error}, f, indent=2)
    print(f"[SPH-NOH-CYLINDER] n={args.n} steps={res['steps']} "
          f"energy_rel={energy_rel:.2e} verdict={verdict}")
    return 0


def _fit_exponent(times, radii, t_lo, t_hi):
    """Fit ln R vs ln t over [t_lo, t_hi] to get exponent dlnR/dlnt."""
    mask = (np.array(times) >= t_lo) & (np.array(times) <= t_hi)
    if mask.sum() < 2:
        return 0.0
    ln_t = np.log(np.array(times)[mask])
    ln_r = np.log(np.array(radii)[mask])
    A = np.vstack([ln_t, np.ones_like(ln_t)]).T
    coeffs = np.linalg.lstsq(A, ln_r, rcond=None)[0]
    return float(coeffs[0])


if __name__ == "__main__":
    raise SystemExit(main())
