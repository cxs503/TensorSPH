"""Test candidate fixes for the E_mech growth (24-res, t_end=0.8).

Candidates:
  spc_interior   : surface_pressure_closure=True, donors=interior (Adami)
  spc_all        : surface_pressure_closure=True, donors=all
  gamma_1_4      : gamma=1.4 (softer EOS)
  gamma_3        : gamma=3
  spc_gamma_1_4  : combination
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK"))

from tensorsph.dam_break import DamBreakConfig  # noqa: E402
from hard_qw38.diagnose_energy import run_instrumented, exact_E0  # noqa: E402


def make_cfg(a, Hdx, c0=20.0, nu=1.0e-6, gamma=7.0, spc=False,
             donors="interior", **kw):
    dx = 2.0 * a / Hdx
    cfg = DamBreakConfig(
        dx=dx, pool_width=10.0 * a, column_width=a, column_height=2.0 * a,
        sound_speed=c0, rho0=1000.0, gravity=9.81, viscosity=nu,
        max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False,
        gamma=gamma, surface_pressure_closure=spc,
        surface_pressure_donors=donors, **kw)
    cfg.dt = cfg.dt_from_courant()
    return cfg


def run_variant(name, a, Hdx, t_end, **kw):
    cfg = make_cfg(a, Hdx, **kw)
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    E0 = exact_E0(a, 1000.0, 9.81)
    t0 = time.perf_counter()
    times, E_k, E_p, E_int, E_int_c, *_ = run_instrumented(cfg)
    el = time.perf_counter() - t0
    Em = [k + p for k, p in zip(E_k, E_p)]
    return {"variant": name, "max_E_mech_over_E0": max(Em) / E0,
            "E_mech_end_over_E0": Em[-1] / E0, "elapsed": el,
            "dt": cfg.dt, "steps": cfg.steps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=float, default=0.2)
    p.add_argument("--Hdx", type=float, default=24.0)
    p.add_argument("--t-end", type=float, default=0.8)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    variants = [
        ("spc_interior", dict(spc=True, donors="interior")),
        ("spc_all", dict(spc=True, donors="all")),
        ("gamma_1_4", dict(gamma=1.4)),
        ("gamma_3", dict(gamma=3.0)),
        ("spc_gamma_1_4", dict(spc=True, donors="interior", gamma=1.4)),
    ]
    results = []
    for name, kw in variants:
        r = run_variant(name, args.a, args.Hdx, args.t_end, **kw)
        results.append(r)
        print(f"  {name:16s} max E_mech/E0={r['max_E_mech_over_E0']:.4f}  "
              f"end={r['E_mech_end_over_E0']:.4f}  ({r['elapsed']:.0f}s)",
              flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
