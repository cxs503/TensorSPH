#!/usr/bin/env python3
"""Sensitivity scan of Monaghan AV parameter alpha in Sedov-Taylor blast wave.

Scans alpha_av values: [0.05, 0.1, 0.2, 0.4, 0.6]
For each alpha, runs the Sedov2D simulation and extracts:
- Shock position (R) at t=0.5
- Peak pressure (pmax) at t=0.5
- Energy conservation residual
- Convergence order (by comparing with reference alpha=1.0)

Outputs: papers/artifacts/wcsph-sedov-viscosity/results.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from tensorsph.compressible.sedov2d import (  # noqa: E402
    Sedov2DConfig,
    run_sedov2d,
    blast_radius,
)


def fit_exponent(series):
    """Fit ln R vs ln t to get the blast-radius exponent."""
    ts = np.array([s["t"] for s in series])
    Rs = np.array([s["R"] for s in series])
    # Fit in the window t in [0.1, 0.5]
    mask = (ts >= 0.1) & (ts <= 0.5)
    if mask.sum() < 3:
        return None
    log_t = np.log(ts[mask])
    log_R = np.log(Rs[mask])
    # Linear fit: log_R = a * log_t + b
    coeffs = np.polyfit(log_t, log_R, 1)
    return coeffs[0]  # slope = exponent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha-values", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4, 0.6])
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--L", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--E", type=float, default=1.0)
    ap.add_argument("--t-end", dest="t_end", type=float, default=0.5)
    ap.add_argument("--h-factor", dest="h_factor", type=float, default=2.5)
    ap.add_argument("--beta-av", dest="beta_av", type=float, default=2.0)
    ap.add_argument("--rho-thresh", dest="rho_thresh", type=float, default=3.0)
    ap.add_argument("--n-out", dest="n_out", type=int, default=21)
    ap.add_argument("--max-steps", dest="max_steps", type=int, default=400000)
    ap.add_argument("--out", dest="out", default="results.json")
    args = ap.parse_args()

    alpha_values = args.alpha_values
    if len(alpha_values) < 5:
        print("Error: at least 5 alpha values required", file=sys.stderr)
        return 1

    results = []
    reference_R = None
    reference_pmax = None
    reference_exponent = None

    for alpha in alpha_values:
        print(f"Running alpha={alpha} ...")
        cfg = Sedov2DConfig(
            n_particles=args.n,
            L=args.L,
            gamma=args.gamma,
            E=args.E,
            t_end=args.t_end,
            h_factor=args.h_factor,
            alpha_av=alpha,
            beta_av=args.beta_av,
            rho_thresh=args.rho_thresh,
            max_steps=args.max_steps,
        )
        output_times = [args.t_end * (0.05 + 0.95 * k / (args.n_out - 1))
                        for k in range(args.n_out)]

        t0 = time.time()
        res = run_sedov2d(cfg, output_times=output_times)
        wall = time.time() - t0

        snaps = res["snapshots"]
        series = []
        for s in snaps:
            R = blast_radius(s, cfg.rho_thresh)
            pmax = float(np.max(s["p"]))
            series.append({"t": s["t"], "R": R, "pmax": pmax})

        # Extract metrics at t_end
        R_final = series[-1]["R"]
        pmax_final = series[-1]["pmax"]
        exponent = fit_exponent(series)
        energy_rel_change = res["energy_rel_change"]

        result = {
            "alpha": alpha,
            "R_final": R_final,
            "pmax_final": pmax_final,
            "exponent": exponent,
            "energy_rel_change": energy_rel_change,
            "steps": res["steps"],
            "t_final": res["t_final"],
            "wall_seconds": wall,
            "series": series,
        }
        results.append(result)

        # Set reference for the first run (alpha=1.0 if present, else first)
        if alpha == 1.0:
            reference_R = R_final
            reference_pmax = pmax_final
            reference_exponent = exponent
        elif reference_R is None:
            reference_R = R_final
            reference_pmax = pmax_final
            reference_exponent = exponent

    # Calculate sensitivity
    for r in results:
        if reference_R is not None:
            r["R_rel_change"] = (r["R_final"] - reference_R) / reference_R if reference_R != 0 else 0
            r["pmax_rel_change"] = (r["pmax_final"] - reference_pmax) / reference_pmax if reference_pmax != 0 else 0
            r["exponent_rel_change"] = (r["exponent"] - reference_exponent) / reference_exponent if reference_exponent != 0 else 0
        else:
            r["R_rel_change"] = 0
            r["pmax_rel_change"] = 0
            r["exponent_rel_change"] = 0

    # Sensitivity ranking
    # Sort by absolute relative change in R_final
    sorted_results = sorted(results, key=lambda x: abs(x["R_rel_change"]))
    sensitivity_ranking = [r["alpha"] for r in sorted_results]

    # Determine if alpha has negligible effect
    # |Delta| < 5% for all metrics
    negligible = all(
        abs(r["R_rel_change"]) < 0.05 and
        abs(r["pmax_rel_change"]) < 0.05 and
        abs(r["exponent_rel_change"]) < 0.05
        for r in results
    )

    output = {
        "alpha_values": alpha_values,
        "results": results,
        "sensitivity_ranking": sensitivity_ranking,
        "negligible_effect": negligible,
        "reference_alpha": 1.0 if 1.0 in alpha_values else alpha_values[0],
    }

    # Ensure output directory exists
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    print(json.dumps({
        "alpha_values": alpha_values,
        "negligible_effect": negligible,
        "sensitivity_ranking": sensitivity_ranking,
        "out": args.out
    }, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
