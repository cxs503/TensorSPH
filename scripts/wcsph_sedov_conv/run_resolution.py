#!/usr/bin/env python3
"""Run one Sedov-Taylor resolution and emit the shock-position / pressure-peak series.

Usage:
  PYTHONPATH=src:. python scripts/wcsph_sedov_conv/run_resolution.py \
      --n 40000 --t-end 0.5 --n-out 21 --out out.json

Emits a JSON with, per output time:
  R(t)   : shock-front radius = max particle radius with rho > rho_thresh
  pmax(t): max particle pressure in the domain
plus config / steps / energy drift.  This is the per-resolution leg of the
wcsph-sedov-convergence study (mission m30854, T1 r2).
"""
import argparse
import json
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--L", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--E", type=float, default=1.0)
    ap.add_argument("--t-end", dest="t_end", type=float, default=0.5)
    ap.add_argument("--h-factor", dest="h_factor", type=float, default=2.5)
    ap.add_argument("--alpha-av", dest="alpha_av", type=float, default=1.0)
    ap.add_argument("--beta-av", dest="beta_av", type=float, default=2.0)
    ap.add_argument("--rho-thresh", dest="rho_thresh", type=float, default=3.0)
    ap.add_argument("--n-out", dest="n_out", type=int, default=21)
    ap.add_argument("--max-steps", dest="max_steps", type=int, default=400000)
    ap.add_argument("--out", dest="out", default="out.json")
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
    # output grid: n_out points from 0.05*t_end to t_end (covers fit window)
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

    out = {
        "n_particles": args.n,
        "dx": cfg.dx,
        "h": cfg.h,
        "config": cfg.as_dict(),
        "steps": res["steps"],
        "t_final": res["t_final"],
        "wall_seconds": wall,
        "energy_initial": res["energy_initial"],
        "energy_final": res["energy_final"],
        "energy_rel_change": res["energy_rel_change"],
        "rho_thresh": cfg.rho_thresh,
        "series": series,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"n": args.n, "h": cfg.h, "steps": res["steps"],
                      "wall_seconds": round(wall, 1),
                      "energy_rel_change": res["energy_rel_change"],
                      "out": args.out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
