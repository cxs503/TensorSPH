#!/usr/bin/env python
"""SPH-3D-DAMBREAK-MARTIN-MOYCE benchmark runner.

3-D dam break: a rectangular water column (width a=0.2 m, height 2a=0.4 m,
spanwise depth 0.2 m) is released against a dry floor inside a tank.  The
dimensionless front position Z/a vs tau = t sqrt(2 g / a) is compared to the
Martin & Moyce (1952) experiment.

Reference-value audit (step 0 of the mission):

* The task spec's reference values (0.45 @ tau=0.452, 0.95 @ tau=0.904,
  1.45 @ tau=1.356) come from ``benchmarks/dam_break/martin_moyce_1952.json``.
  The repository's own integrity audit
  (``benchmarks/dam_break/reference_audit.json``, 2026-11-05) grades that
  table **WITHHELD / synthetic-looking / usable_as_validation_target=false**:
  the abscissa is the exact arithmetic sequence tau = 0.226 k and every
  ordinate is an exact multiple of 0.05, which a digitised 1952 figure cannot
  reproduce.  The spec values are therefore reported but NOT used as the
  grading target.
* The independent cross-check digitisation
  (``benchmarks/dam_break/martin_moyce_1952_crosscheck.json``, value-identical
  with Lethe's dam-break post-processing) is used as the primary reference.
  It measures X/a from the wall; Z/a = X/a - 1.

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-3D-DAMBREAK-MARTIN-MOYCE/run.py \
        --resolutions 10 16 24 --t-end 1.0

Writes ``results.json`` (and ``front_*.png``) next to this file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402

from tensorsph.dam_break_3d import (  # noqa: E402
    DamBreak3DConfig,
    run_case,
)

# --------------------------------------------------------------------------- #
# Reference tables (loaded from the repository, not hard-coded)
# --------------------------------------------------------------------------- #

def load_bundled_table():
    """The WITHHELD bundled table (Z/a measured from the initial column face)."""
    path = os.path.join(REPO, "benchmarks", "dam_break", "martin_moyce_1952.json")
    with open(path) as fh:
        doc = json.load(fh)
    return [(float(r["tau"]), float(r["Z_over_a"])) for r in doc["data"]]


def load_crosscheck_table():
    """Independent digitisation (X/a from the wall; Z/a = X/a - 1)."""
    path = os.path.join(
        REPO, "benchmarks", "dam_break", "martin_moyce_1952_crosscheck.json")
    with open(path) as fh:
        doc = json.load(fh)
    return [(float(r["tau"]), float(r["X_over_a"]) - 1.0) for r in doc["data"]]


def interp(tau_vals, za_vals, tau_q):
    """Linear interpolation of (tau, Z/a) at tau_q (clamped at the ends)."""
    if tau_q <= tau_vals[0]:
        return za_vals[0]
    if tau_q >= tau_vals[-1]:
        return za_vals[-1]
    for i in range(1, len(tau_vals)):
        if tau_vals[i] >= tau_q:
            t0, t1 = tau_vals[i - 1], tau_vals[i]
            v0, v1 = za_vals[i - 1], za_vals[i]
            w = 0.0 if t1 == t0 else (tau_q - t0) / (t1 - t0)
            return v0 + w * (v1 - v0)
    return za_vals[-1]


# --------------------------------------------------------------------------- #
# One resolution rung
# --------------------------------------------------------------------------- #

def run_rung(a_over_dx: int, t_end: float, args) -> dict:
    a = 0.2
    H = 0.4
    depth = 0.2
    dx = a / a_over_dx
    h = args.h_over_dx * dx

    cfg = DamBreak3DConfig(
        dx=dx,
        tank_height=args.tank_height,
        tank_depth=depth,
        column_width=a,
        column_depth=depth,
        column_height=H,
        pool_width=args.tank_width,
        pool_depth=args.tank_height,
        sound_speed=args.c0,
        rho0=args.rho0,
        gamma=args.gamma,
        gravity=args.g,
        h_factor=args.h_over_dx,
        viscosity=args.viscosity,
        wall_layers=args.wall_layers,
        device=args.device,
        hydrostatic_init=True,
        density_calibration=True,
    )
    cfg.dt = cfg.dt_from_courant()
    steps = int(math.ceil(t_end / cfg.dt))
    cfg.steps = steps
    cfg.output_every = max(1, steps // 200)

    n_x = int(round(a / dx))
    n_y = int(round(H / dx))
    n_z = int(round(depth / dx))
    n_est = n_x * n_y * n_z

    print(f"[rung a/dx={a_over_dx}] dx={dx:.6g} h={h:.6g} dt={cfg.dt:.3e} "
          f"steps={steps} particles~{n_est}", flush=True)
    t0 = time.time()
    run = run_case(cfg, seed=12345)
    wall = time.time() - t0

    tau, za = run.dimensionless(cfg)
    # Sample the front trajectory at the reference tau values.
    ref_taus = [0.452, 0.904, 1.356]
    got = {f"tau_{t:.3f}": interp(tau, za, t) for t in ref_taus}

    # Full trajectory (downsampled) for the figure and convergence check.
    stride = max(1, len(tau) // 400)
    traj = [{"tau": tau[i], "Z_over_a": za[i]}
            for i in range(0, len(tau), stride)]

    print(f"[rung a/dx={a_over_dx}] wall={wall:.1f}s "
          f"mass_drift={run.mass_drift:.2e} "
          f"energy_drift={run.energy_drift:.2e} "
          f"escaped={run.escaped} "
          f"front(0)={run.front[0]:.4f} front(end)={run.front[-1]:.4f}",
          flush=True)

    return {
        "a_over_dx": a_over_dx,
        "dx": dx,
        "dt": cfg.dt,
        "steps": run.steps_taken,
        "simulated_time": run.simulated_time,
        "particles": int(run.final_positions.shape[0]),
        "wall_seconds": wall,
        "mass_drift": run.mass_drift,
        "energy_drift": run.energy_drift,
        "escaped": run.escaped,
        "max_speed": run.max_speed,
        "max_density_compression": run.max_density_compression,
        "got": got,
        "trajectory": traj,
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolutions", type=int, nargs="+", default=[10, 16, 24])
    ap.add_argument("--t-end", type=float, default=1.0)
    ap.add_argument("--h-over-dx", type=float, default=1.3)
    ap.add_argument("--c0", type=float, default=25.0)
    ap.add_argument("--rho0", type=float, default=1000.0)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--g", type=float, default=9.81)
    ap.add_argument("--viscosity", type=float, default=0.001)
    ap.add_argument("--wall-layers", type=int, default=3)
    ap.add_argument("--tank-width", type=float, default=2.5)
    ap.add_argument("--tank-height", type=float, default=0.5)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    bundled = load_bundled_table()
    crosscheck = load_crosscheck_table()
    b_tau = [t for t, _ in bundled]
    b_za = [z for _, z in bundled]
    c_tau = [t for t, _ in crosscheck]
    c_za = [z for _, z in crosscheck]

    rungs = []
    for a_over_dx in args.resolutions:
        rungs.append(run_rung(a_over_dx, args.t_end, args))

    # ------------------------------------------------------------------ #
    # Grading: compare the finest rung to the cross-check reference.
    # ------------------------------------------------------------------ #
    finest = rungs[-1]
    ref_taus = [0.452, 0.904, 1.356]
    ref_cross = {f"tau_{t:.3f}": interp(c_tau, c_za, t) for t in ref_taus}
    ref_bundled = {f"tau_{t:.3f}": interp(b_tau, b_za, t) for t in ref_taus}

    rel_err_cross = {
        k: abs(finest["got"][k] - ref_cross[k]) / abs(ref_cross[k])
        for k in ref_cross
    }
    rel_err_bundled = {
        k: abs(finest["got"][k] - ref_bundled[k]) / abs(ref_bundled[k])
        for k in ref_bundled
    }

    # The task's declared tolerance is on tau=0.904 with rel_tol=0.1.
    tol_key = "tau_0.904"
    tol = 0.1
    verdict = "PASS" if rel_err_cross[tol_key] <= tol else "FAIL"

    # Convergence: relative L2 difference of Z/a between adjacent rungs.
    def rel_l2(coarse, fine, limit_tau):
        ct = [s["tau"] for s in coarse["trajectory"]]
        cz = [s["Z_over_a"] for s in coarse["trajectory"]]
        ft = [s["tau"] for s in fine["trajectory"]]
        fz = [s["Z_over_a"] for s in fine["trajectory"]]
        limit = min(limit_tau, ct[-1], ft[-1])
        if limit <= 0:
            return None
        n = 40
        num = den = 0.0
        for k in range(n + 1):
            t = limit * k / n
            c = interp(ct, cz, t)
            f = interp(ft, fz, t)
            num += (c - f) ** 2
            den += f ** 2
        return math.sqrt(num / den) if den > 0 else None

    conv = {}
    for i in range(len(rungs) - 1):
        limit_tau = min(rungs[i]["trajectory"][-1]["tau"],
                        rungs[i + 1]["trajectory"][-1]["tau"], 1.356)
        conv[f"{rungs[i]['a_over_dx']}_to_{rungs[i+1]['a_over_dx']}"] = (
            rel_l2(rungs[i], rungs[i + 1], limit_tau))

    results = {
        "case": "SPH-3D-DAMBREAK-MARTIN-MOYCE",
        "t_end": args.t_end,
        "resolutions": args.resolutions,
        "rungs": rungs,
        "reference": {
            "bundled_WITHHELD": {
                "path": "benchmarks/dam_break/martin_moyce_1952.json",
                "audit": "benchmarks/dam_break/reference_audit.json "
                         "(grade WITHHELD, usable_as_validation_target=false)",
                "values": ref_bundled,
            },
            "crosscheck_primary": {
                "path": "benchmarks/dam_break/martin_moyce_1952_crosscheck.json",
                "origin": "value-identical with Lethe dam-break post-processing",
                "values": ref_cross,
            },
        },
        "got_finest": finest["got"],
        "rel_error_vs_crosscheck": rel_err_cross,
        "rel_error_vs_bundled": rel_err_bundled,
        "tolerance": {"key": tol_key, "rel_tol": tol},
        "verdict": verdict,
        "convergence_rel_l2": conv,
    }

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults written to {args.out}")
    print(f"verdict (vs cross-check, {tol_key}): {verdict} "
          f"(rel_err={rel_err_cross[tol_key]:.3f} <= {tol})")
    print(f"rel_err vs cross-check: {rel_err_cross}")
    print(f"rel_err vs bundled(WITHHELD): {rel_err_bundled}")
    print(f"convergence rel_l2: {conv}")

    # ------------------------------------------------------------------ #
    # Figure: front trajectory vs both reference tables.
    # ------------------------------------------------------------------ #
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        for r in rungs:
            ts = [s["tau"] for s in r["trajectory"]]
            zs = [s["Z_over_a"] for s in r["trajectory"]]
            ax.plot(ts, zs, "-o", markersize=2,
                    label=f"SPH 3-D a/dx={r['a_over_dx']}")
        bt = [t for t, _ in bundled]
        bz = [z for _, z in bundled]
        ax.plot(bt, bz, "k--", linewidth=2,
                label="bundled table (WITHHELD)")
        ct = [t for t, _ in crosscheck]
        cz = [z for _, z in crosscheck]
        ax.plot(ct, cz, "r^-", markersize=5,
                label="cross-check (Lethe digitisation)")
        ax.set_xlabel(r"$\tau = t\sqrt{2g/a}$", fontsize=12)
        ax.set_ylabel(r"$Z/a$", fontsize=12)
        ax.set_title("3-D Dam Break: Front Trajectory vs Martin & Moyce (1952)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 3.2)
        ax.set_ylim(0, 3.2)
        plt.tight_layout()
        png = os.path.join(HERE, "front_trajectory.png")
        plt.savefig(png, dpi=150)
        plt.close()
        print(f"figure saved to {png}")
    except Exception as e:  # pragma: no cover
        print(f"figure generation failed: {e}")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
