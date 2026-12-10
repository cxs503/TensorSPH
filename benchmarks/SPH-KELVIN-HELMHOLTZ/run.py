#!/usr/bin/env python3
"""SPH-KELVIN-HELMHOLTZ one-click reproduction (mission 31074).

Two-layer shear flow in a periodic box (``Lx = Ly = 2 pi``): upper layer
``rho1 = 1000`` kg/m^3 at ``U1 = +0.5`` m/s, lower layer ``rho2 = 500``
kg/m^3 at ``U2 = -0.5`` m/s (``dU = 1.0``), single Fourier mode ``k = 1.0``
1/m.  The linear Kelvin-Helmholtz growth rate (imaginary part of the
dispersion relation, Drazin & Reid 1981 ch. 3) is

    sigma = k sqrt(rho1 rho2) dU / (rho1 + rho2) = 0.471405 1/s

and the mean-flow advection (real part) is ``omega_r = 0.166667`` 1/s -- the
latter is the value quoted by the benchmark spec (m31074), which is *not* the
growth rate (see ``verdict.json`` for the derivation).

The growth rate is measured as the least-squares slope of ``ln a(t)`` over the
declared linear-regime window ``[fit_lo, fit_hi]`` (default ``[0.6, 1.2]`` s:
after the acoustic transient ``Lx/c0 ~ 0.16`` s has settled, before the
nonlinear roll-up).

Usage (from the repo root)::

    PYTHONPATH=src:. python3 benchmarks/SPH-KELVIN-HELMHOLTZ/run.py \
        --resolutions 32 64 128 --t-end 5.0

Writes ``results.json`` (one row per resolution) and ``verdict.json``.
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

from tensorsph.kelvin_helmholtz import KHConfig, run_case, theory_growth_rate  # noqa: E402

MISSION_ID = 31074
REL_TOL = 0.10


def run_one(n: int, t_end: float, fit_lo: float, fit_hi: float,
            out_dir: Path) -> dict:
    t0 = time.time()
    cfg = KHConfig(n=n, t_end=t_end, fit_lo=fit_lo, fit_hi=fit_hi, delta_sph=0.5)
    print(f"[N={n}] dx={cfg.dx:.4f} h={cfg.h:.4f} t_end={t_end} "
          f"fit=[{fit_lo},{fit_hi}]", flush=True)
    res = run_case(cfg, snapshot=False,
                   progress=lambda t, a, v: print(
                       f"  [N={n}] t={t:.3f} a={a:.5f} vmax={v:.2f} "
                       f"{time.time() - t0:.0f}s", flush=True))
    res["wall_seconds"] = time.time() - t0
    res["n"] = n
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"results_n{n}.json").write_text(json.dumps(res))
    fit = res.get("fit") or {}
    sigma = fit.get("sigma")
    if isinstance(sigma, (int, float)) and math.isfinite(sigma):
        print(f"  [N={n}] sigma={sigma:.4f} 1/s "
              f"({100 * (res['sigma_over_theory'] - 1):+.1f}% vs theory) "
              f"r2={fit['r2']:.4f} in {res['wall_seconds']:.0f}s", flush=True)
    else:
        print(f"  [N={n}] no usable fit window (n_fit={fit.get('n_fit')})",
              flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--t-end", type=float, default=5.0)
    ap.add_argument("--fit-lo", type=float, default=0.6)
    ap.add_argument("--fit-hi", type=float, default=1.2)
    ap.add_argument("--out", type=str, default=str(HERE / "out"))
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out_dir = Path(args.out)

    ref = theory_growth_rate(KHConfig())
    rows = []
    for n in args.resolutions:
        rows.append(run_one(n, args.t_end, args.fit_lo, args.fit_hi, out_dir))

    # ---- verdict -----------------------------------------------------------
    per_res = []
    for r in rows:
        fit = r.get("fit") or {}
        sigma = fit.get("sigma")
        ok = bool(isinstance(sigma, (int, float)) and math.isfinite(sigma)
                  and abs(sigma - ref["sigma"]) / ref["sigma"] <= REL_TOL)
        per_res.append({
            "n": r["n"], "dx": r["derived"]["dx"],
            "particles": r["derived"]["particles"],
            "steps": r["derived"]["steps"],
            "sigma": sigma if isinstance(sigma, (int, float)) else None,
            "sigma_over_theory": r.get("sigma_over_theory"),
            "sigma_over_spec": r.get("sigma_over_spec"),
            "r2": fit.get("r2"),
            "n_fit": fit.get("n_fit"),
            "fit_window": fit.get("window"),
            "within_10pct": ok,
        })
    all_pass = all(p["within_10pct"] for p in per_res)

    verdict = {
        "mission_id": MISSION_ID,
        "headline": "PASS" if all_pass else "FAIL",
        "code": "SPH-KELVIN-HELMHOLTZ",
        "physics": ("Two-layer shear flow in a periodic box (Lx=Ly=2 pi): "
                    "upper rho1=1000 kg/m^3 U1=+0.5 m/s, lower rho2=500 "
                    "kg/m^3 U2=-0.5 m/s, single Fourier mode k=1.0 1/m. "
                    "The KH instability grows at the linear dispersion-relation "
                    "rate sigma = k sqrt(rho1 rho2) dU/(rho1+rho2)."),
        "reference": {
            "sigma_theory": ref["sigma"],
            "omega_r_advection": ref["omega_r"],
            "spec_omega": ref["spec_omega"],
            "note": ("The benchmark spec (m31074) quotes omega=0.166667 1/s "
                     "from omega^2=(k^2 dU^2/4)(rho1-rho2)^2/(rho1+rho2)^2. "
                     "That expression is algebraically the REAL part "
                     "(mean-flow advection) of the dispersion relation, "
                     "NOT the growth rate. The growth rate (imaginary part) "
                     "is sigma = k sqrt(rho1 rho2) dU/(rho1+rho2) = 0.471405 "
                     "1/s. The spec's formula vanishes for equal densities "
                     "(where the classic vortex-sheet result is k dU/2), "
                     "while the correct one does not."),
        },
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "measured_growth_rate_vs_dispersion_relation"},
        "per_resolution": per_res,
        "all_pass": all_pass,
        "repro_cmd": ("PYTHONPATH=src:. python3 "
                      "benchmarks/SPH-KELVIN-HELMHOLTZ/run.py "
                      "--resolutions 32 64 128 --t-end 5.0"),
        "artifacts": [
            "benchmarks/SPH-KELVIN-HELMHOLTZ/case.json",
            "benchmarks/SPH-KELVIN-HELMHOLTZ/run.py",
            "benchmarks/SPH-KELVIN-HELMHOLTZ/results.json",
            "benchmarks/SPH-KELVIN-HELMHOLTZ/verdict.json",
        ],
        "fail_stage": None if all_pass else "growth_rate_fit",
        "failure_reason": (None if all_pass else
                           "measured growth rate outside 10% of the "
                           "dispersion-relation value at one or more "
                           "resolutions"),
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"wrote {out_dir / 'verdict.json'} "
          f"({sum(1 for p in per_res if p['within_10pct'])}/{len(per_res)} "
          f"within 10%)")


if __name__ == "__main__":
    main()
