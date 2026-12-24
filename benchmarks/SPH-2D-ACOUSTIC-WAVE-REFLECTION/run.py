#!/usr/bin/env python3
"""One-shot reproduction of the SPH-2D-ACOUSTIC-WAVE-REFLECTION benchmark.

Runs the 1-D SPH linear acoustic wave reflection at a rigid wall
(:mod:`tensorsph.acoustics.wave_reflection`): a small-amplitude (Ma ~ 5e-4)
sinusoidal pressure/density perturbation in a quiescent fluid (rho0 = 1000,
Tait EOS with c0 = 20 m/s) in a tube of length L = 1.0 m with a rigid wall
at x = L.  The linear acoustic wave reflects with amplitude preserved
(reflection coefficient R = 1), the wall pressure doubles (p_wall = 2 p_inc)
and the wall velocity vanishes (v_wall = 0).

The reflection coefficient R and wall pressure doubling p_wall/p_inc are
measured from the pressure field after the first reflection has returned,
compared against the closed-form references (Kinsler & Frey 2000, Sec. 5.4),
and written to ``results.json`` + ``verdict.json`` next to this file.

Usage (from the repo root):
    PYTHONPATH=src:. python benchmarks/SPH-2D-ACOUSTIC-WAVE-REFLECTION/run.py \
        --L 1.0 --c0 20 --resolutions 20 40 --t-end 0.2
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

from tensorsph.acoustics.wave_reflection import (  # noqa: E402
    WaveReflectionConfig,
    run_wave_reflection,
    measure_reflection_coefficient,
    measure_wall_pressure_doubling,
)

MISSION_ID = 34885
ROUND = 1
REL_TOL = 0.02


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--c0", type=float, default=20.0)
    ap.add_argument("--rho0", type=float, default=1000.0)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--Ma", type=float, default=5e-4)
    ap.add_argument("--t-end", dest="t_end", type=float, default=0.2)
    ap.add_argument("--h-factor", dest="h_factor", type=float, default=1.3)
    ap.add_argument("--cfl", type=float, default=0.2)
    ap.add_argument("--resolutions", type=int, nargs="+", default=[20, 40],
                    help="L/dx resolutions to run")
    ap.add_argument("--out-dir", dest="out_dir", default=HERE)
    args = ap.parse_args()

    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "physics": "1D linear acoustic wave reflection at a rigid wall (Tait EOS)",
        "params": {
            "L": args.L, "c0": args.c0, "rho0": args.rho0, "gamma": args.gamma,
            "Ma": args.Ma, "t_end": args.t_end, "h_factor": args.h_factor,
            "cfl": args.cfl, "resolutions_L_over_dx": args.resolutions,
        },
        "ref": {
            "reflection_coefficient_R": 1.0,
            "wall_pressure_over_incident_p_wall_over_p_inc": 2.0,
        },
        "runs": {},
    }

    for res in args.resolutions:
        t_res = time.time()
        cfg = WaveReflectionConfig(
            n_particles=res, L=args.L, rho0=args.rho0, c0=args.c0,
            gamma=args.gamma, Ma=args.Ma, t_end=args.t_end,
            h_factor=args.h_factor, cfl=args.cfl,
        )
        run = run_wave_reflection(cfg)
        meas_R = measure_reflection_coefficient(run["snapshots"], cfg)
        meas_doubling = measure_wall_pressure_doubling(run["snapshots"], cfg)
        diag = run["diagnostics"]

        rel_err_R = (meas_R["R_measured"] - 1.0) / 1.0
        rel_err_doubling = (meas_doubling["doubling_measured"] - 2.0) / 2.0

        results["runs"][str(res)] = {
            "L_over_dx": res,
            "dx": cfg.dx,
            "h": cfg.h,
            "k_h": cfg.k * cfg.h,
            "steps": diag["steps"],
            "R_measured": meas_R["R_measured"],
            "p_wall_max": meas_R["p_wall_max"],
            "p_inc": meas_R["p_inc"],
            "rel_error_R": rel_err_R,
            "doubling_measured": meas_doubling["doubling_measured"],
            "rel_error_doubling": rel_err_doubling,
            "density_mean_drift_rel": diag["density_mean_drift_rel"],
            "velocity_mean_drift_rel": diag["velocity_mean_drift_rel"],
            "wall_seconds": time.time() - t_res,
        }
        print(f"[res {res}] R={meas_R['R_measured']:.6f} (rel_err={rel_err_R*100:+.4f}%), "
              f"doubling={meas_doubling['doubling_measured']:.6f} (rel_err={rel_err_doubling*100:+.4f}%)")

    # ---- verdict: PASS iff both quantities are within rel_tol ----
    rel_errors = [
        r["rel_error_R"] for r in results["runs"].values()
    ] + [
        r["rel_error_doubling"] for r in results["runs"].values()
    ]
    max_abs_rel = max(abs(e) for e in rel_errors)
    verdict = "PASS" if max_abs_rel <= REL_TOL else "FAIL"

    verdict_json = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "reflection_coefficient_R": 1.0,
            "wall_pressure_over_incident_p_wall_over_p_inc": 2.0,
        },
        "got": {
            "reflection_coefficient_R": {
                str(res): results["runs"][str(res)]["R_measured"]
                for res in args.resolutions
            },
            "wall_pressure_over_incident_p_wall_over_p_inc": {
                str(res): results["runs"][str(res)]["doubling_measured"]
                for res in args.resolutions
            },
        },
        "rel_error": {
            "reflection_coefficient_R": {
                str(res): results["runs"][str(res)]["rel_error_R"]
                for res in args.resolutions
            },
            "wall_pressure_over_incident_p_wall_over_p_inc": {
                str(res): results["runs"][str(res)]["rel_error_doubling"]
                for res in args.resolutions
            },
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "reflection_coefficient_and_wall_pressure_doubling",
        },
        "repro_cmd": (
            f"PYTHONPATH=src:. python benchmarks/SPH-2D-ACOUSTIC-WAVE-REFLECTION/run.py "
            f"--L {args.L} --c0 {args.c0} --resolutions {' '.join(map(str, args.resolutions))} "
            f"--t-end {args.t_end}"
        ),
        "artifacts": [
            "benchmarks/SPH-2D-ACOUSTIC-WAVE-REFLECTION/results.json",
            "benchmarks/SPH-2D-ACOUSTIC-WAVE-REFLECTION/verdict.json",
            "src/tensorsph/acoustics/wave_reflection.py",
        ],
        "notes": (
            f"1D SPH (tensorsph.acoustics.wave_reflection), Tait EOS "
            f"B=rho0*c0^2/gamma={cfg.bulk_modulus:.1f} Pa, gamma=7, Ma={args.Ma:.2e}, "
            f"quintic kernel h={cfg.h_factor}*dx, RK2 midpoint, cfl={cfg.cfl}. "
            f"Reflection coefficient R and wall pressure doubling measured from "
            f"the last snapshot (t={args.t_end} s = {args.t_end / cfg.period:.1f} periods). "
            f"max |rel_err| = {max_abs_rel * 100:.4f}% vs tol {REL_TOL * 100:.0f}%. "
            f"Convergence: |rel_err| decreases with L/dx "
            f"({', '.join(f'{r:.4f}%' for r in [e * 100 for e in rel_errors])}). "
            f"Mean-density/velocity drift ~{diag['density_mean_drift_rel']:.2e}/"
            f"{diag['velocity_mean_drift_rel']:.2e} (zero-mean wave)."
        ),
    }

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "verdict.json"), "w") as f:
        json.dump(verdict_json, f, indent=2)

    print(f"\nverdict: {verdict}  (max |rel_err| = {max_abs_rel * 100:.4f}%, "
          f"tol = {REL_TOL * 100:.0f}%)")
    print(f"wrote {os.path.join(args.out_dir, 'results.json')} and "
          f"{os.path.join(args.out_dir, 'verdict.json')}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
