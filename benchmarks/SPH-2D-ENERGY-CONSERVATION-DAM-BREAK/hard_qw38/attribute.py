"""Attribution experiments: which mechanism creates the mechanical energy?

Runs the 24-res dam break (the failing case) under controlled variants and
reports max E_mech/E0 for each.  Variants:
  baseline            : clamped Tait EOS, no renormalisation (expect 1.0852)
  c0_50 / c0_100      : higher sound speed (less compressibility)
  unclamped           : Tait EOS without the p>=0 clamp (monkeypatch)
  renorm              : Shepard density renormalisation on
  c0_50_renorm        : combination
  visc_0              : zero viscosity (isolate viscous contribution)

Run:
  PYTHONPATH=src:. python .../hard_qw38/attribute.py --t-end 0.8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK"))

import tensorsph.droplet_impact as di  # noqa: E402
from tensorsph.dam_break import DamBreakConfig  # noqa: E402
from hard_qw38.diagnose_energy import run_instrumented, exact_E0  # noqa: E402


def make_cfg(a, Hdx, c0, nu, renorm, **kw):
    dx = 2.0 * a / Hdx
    cfg = DamBreakConfig(
        dx=dx, pool_width=10.0 * a, column_width=a, column_height=2.0 * a,
        sound_speed=c0, rho0=1000.0, gravity=9.81, viscosity=nu,
        max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False,
        density_renormalization=renorm, **kw)
    cfg.dt = cfg.dt_from_courant()
    return cfg


def run_variant(name, a, Hdx, t_end, c0=20.0, nu=1.0e-6, renorm=False,
                unclamped=False, **kw):
    # monkeypatch the EOS clamp if requested
    orig = di.tait_pressure
    if unclamped:
        def unclamped_tait(rho, cfg):
            bulk = cfg.rho0 * cfg.sound_speed ** 2 / cfg.gamma
            ratio = (rho / cfg.rho0).clamp_min(0.01)
            return bulk * (ratio.pow(cfg.gamma) - 1.0)  # no clamp_min(0)
        di.tait_pressure = unclamped_tait
    try:
        cfg = make_cfg(a, Hdx, c0, nu, renorm, **kw)
        cfg.steps = int(round(t_end / cfg.dt))
        cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
        E0 = exact_E0(a, 1000.0, 9.81)
        t0 = time.perf_counter()
        times, E_k, E_p, E_int, *_ = run_instrumented(cfg)
        el = time.perf_counter() - t0
        Em = [k + p for k, p in zip(E_k, E_p)]
        return {"variant": name, "max_E_mech_over_E0": max(Em) / E0,
                "E_mech_end_over_E0": Em[-1] / E0, "elapsed": el,
                "dt": cfg.dt, "steps": cfg.steps}
    finally:
        di.tait_pressure = orig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=float, default=0.2)
    p.add_argument("--Hdx", type=float, default=24.0)
    p.add_argument("--t-end", type=float, default=0.8)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    variants = [
        ("baseline", dict()),
        ("c0_50", dict(c0=50.0)),
        ("c0_100", dict(c0=100.0)),
        ("unclamped", dict(unclamped=True)),
        ("renorm", dict(renorm=True)),
        ("c0_50_renorm", dict(c0=50.0, renorm=True)),
        ("visc_0", dict(nu=0.0)),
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
