#!/usr/bin/env python3
"""One-shot reproduction of the SPH-SEDOV-BLAST benchmark.

Runs the 2-D compressible SPH Sedov blast wave
(:mod:`tensorsph.compressible.sedov2d`), measures the self-similar
blast-radius exponent and the shock-front density ratio, compares them
against the analytic references, and writes ``results.json`` +
``verdict.json`` next to this file.

Usage (from the repo root):
    PYTHONPATH=src:. python benchmarks/SPH-SEDOV-BLAST/run.py \
        --gamma 1.4 --E 1.0 --t-end 0.5 --n 40000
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

from tensorsph.compressible.sedov2d import (  # noqa: E402
    Sedov2DConfig,
    run_sedov2d,
    blast_radius,
    fit_exponent,
    shock_front_density_ratio,
)

MISSION_ID = 30315
ROUND = 1
REL_TOL = 0.10
FIT_T_LO, FIT_T_HI = 0.1, 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--E", type=float, default=1.0)
    ap.add_argument("--t-end", dest="t_end", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--L", type=float, default=2.0)
    ap.add_argument("--h-factor", dest="h_factor", type=float, default=2.5)
    ap.add_argument("--alpha-av", dest="alpha_av", type=float, default=1.0)
    ap.add_argument("--beta-av", dest="beta_av", type=float, default=2.0)
    ap.add_argument("--rho-thresh", dest="rho_thresh", type=float, default=3.0)
    ap.add_argument("--n-out", dest="n_out", type=int, default=21)
    ap.add_argument("--max-steps", dest="max_steps", type=int, default=400000)
    ap.add_argument("--out-dir", dest="out_dir", default=HERE)
    args = ap.parse_args()

    cfg = Sedov2DConfig(
        n_particles=args.n,
        L=args.L,
        gamma=args.gamma,
        E=args.E,
        t_end=args.t_end,
        h_factor=args.h_factor,
        alpha_av=args.alpha_av,
        beta_av=args.beta_av,
        rho_thresh=args.rho_thresh,
        max_steps=args.max_steps,
    )
    # output grid: 21 points from 0.05*t_end to t_end (covers the fit window)
    output_times = [args.t_end * (0.05 + 0.95 * k / (args.n_out - 1))
                    for k in range(args.n_out)]

    t0 = time.time()
    res = run_sedov2d(cfg, output_times=output_times)
    wall = time.time() - t0

    snaps = res["snapshots"]
    times = [s["t"] for s in snaps]
    radii = [blast_radius(s, cfg.rho_thresh) for s in snaps]
    exponent = fit_exponent(times, radii, FIT_T_LO, FIT_T_HI)

    # shock-front density ratio: use the last snapshot in the fit window
    # (strongest, most self-similar shock)
    t_ref = max(t for t in times if t <= FIT_T_HI + 1e-12)
    snap_ref = next(s for s in snaps if abs(s["t"] - t_ref) < 1e-12)
    R_ref = blast_radius(snap_ref, cfg.rho_thresh)
    rho_ratio = shock_front_density_ratio(snap_ref, R_ref, cfg.rho0,
                                          cfg.annulus)

    # reference values (verified against Sedov 1959 / Taylor 1950 and the
    # strong-shock Rankine-Hugoniot jump; see case.json)
    ref_exponent = 2.0 / (2.0 + 2.0)          # 2/(d+2), d=2
    ref_rho_ratio = (args.gamma + 1.0) / (args.gamma - 1.0)

    got = {
        "blast_radius_exponent_dlnR_over_dlnt": exponent,
        "shock_front_density_ratio_rho_s_over_rho0": rho_ratio,
    }
    ref = {
        "blast_radius_exponent_dlnR_over_dlnt": ref_exponent,
        "shock_front_density_ratio_rho_s_over_rho0": ref_rho_ratio,
    }
    rel_error = {
        "blast_radius_exponent_dlnR_over_dlnt":
            abs(got["blast_radius_exponent_dlnR_over_dlnt"]
                - ref["blast_radius_exponent_dlnR_over_dlnt"])
            / abs(ref["blast_radius_exponent_dlnR_over_dlnt"]),
        "shock_front_density_ratio_rho_s_over_rho0":
            abs(got["shock_front_density_ratio_rho_s_over_rho0"]
                - ref["shock_front_density_ratio_rho_s_over_rho0"])
            / abs(ref["shock_front_density_ratio_rho_s_over_rho0"]),
    }

    # tolerance applies to the exponent (per case.json); the density ratio is
    # judged with the same rel_tol for a uniform PASS/FAIL.
    tol = REL_TOL
    pass_exp = rel_error["blast_radius_exponent_dlnR_over_dlnt"] <= tol
    pass_rho = rel_error["shock_front_density_ratio_rho_s_over_rho0"] <= tol
    verdict = "PASS" if (pass_exp and pass_rho) else "FAIL"

    results = {
        "code": "SPH-SEDOV-BLAST",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "config": cfg.as_dict(),
        "steps": res["steps"],
        "t_final": res["t_final"],
        "wall_seconds": wall,
        "energy_initial": res["energy_initial"],
        "energy_final": res["energy_final"],
        "energy_rel_change": res["energy_rel_change"],
        "fit_window": [FIT_T_LO, FIT_T_HI],
        "rho_thresh": cfg.rho_thresh,
        "t_ref_density": t_ref,
        "R_at_t_ref": R_ref,
        "R_series": [{"t": tt, "R": rr} for tt, rr in zip(times, radii)],
        "got": got,
        "ref": ref,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": tol},
        "pass": {"exponent": pass_exp, "rho_ratio": pass_rho},
        "verdict": verdict,
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": tol,
                      "quantity": "blast_radius_exponent_fit_over_t_0.1_to_0.5"},
        "repro_cmd": ("PYTHONPATH=src:. python benchmarks/SPH-SEDOV-BLAST/run.py "
                      f"--gamma {args.gamma} --E {args.E} --t-end {args.t_end} "
                      f"--n {args.n}"),
        "artifacts": ["benchmarks/SPH-SEDOV-BLAST/results.json",
                      "benchmarks/SPH-SEDOV-BLAST/verdict.json"],
        "notes": (
            f"2D compressible SPH (tensorsph.compressible.sedov2d), "
            f"{res['steps']} steps, wall {wall:.0f}s. "
            f"Exponent fit over t in [{FIT_T_LO},{FIT_T_HI}] "
            f"(rho_thresh={cfg.rho_thresh}); shock-front density at "
            f"t={t_ref:.3f} in annulus r in [{(1-cfg.annulus)*R_ref:.3f},"
            f"{R_ref:.3f}]. Energy drift {res['energy_rel_change']:.2e}."
        ),
    }
    with open(os.path.join(args.out_dir, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)

    print(json.dumps({"verdict": verdict, "got": got, "ref": ref,
                      "rel_error": rel_error, "steps": res["steps"],
                      "wall_seconds": wall}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
