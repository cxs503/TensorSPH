"""Diagnostic run for SPH-2D-ENERGY-CONSERVATION-DAM-BREAK.

Monitors kinetic, potential, and total energy at every step to identify
when and where energy is gained.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

# Ensure the local src is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))

from tensorsph.dam_break import DamBreakConfig, run_case


def exact_E0(a: float, rho0: float, g: float) -> float:
    return 2.0 * rho0 * g * a ** 3


def run_diagnostic(a: float, H_over_dx: float, args):
    a = float(a)
    column_width = a
    column_height = 2.0 * a
    dx = column_height / float(H_over_dx)
    cfg = DamBreakConfig(
        dx=dx,
        pool_width=args.tank_width if args.tank_width is not None else 10.0 * a,
        column_width=column_width,
        column_height=column_height,
        sound_speed=args.c0,
        rho0=args.rho0,
        gravity=args.g,
        viscosity=args.nu,
        max_courant=args.max_courant,
        device=args.device,
        wall_friction=0.0,
        density_diffusion=0.0,
        adaptive_dt=False,
        hydrostatic_init=args.hydrostatic_init,
    )
    cfg.dt = cfg.dt_from_courant()
    span = args.t_end
    cfg.steps = int(round(span / cfg.dt))
    cfg.output_every = 100  # Every 100 steps
    
    started = time.perf_counter()
    run = run_case(cfg)
    elapsed = time.perf_counter() - started
    
    E0 = exact_E0(a, args.rho0, args.g)
    
    max_E = 0.0
    max_E_step = 0
    for step, (t, ke, pe) in enumerate(zip(run.times, run.kinetic_energy, run.potential_energy)):
        E = ke + pe
        if step % 10 == 0 or step == len(run.times) - 1:
            print(f"  Step {step:5d}: t={t:.4f}, KE={ke:.4f}, PE={pe:.4f}, E={E:.4f}, E/E0={E/E0:.4f}")
            if E > max_E:
                max_E = E
                max_E_step = step
    
    return max_E / E0, max_E_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[24.0])
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--nu", type=float, default=1e-6)
    parser.add_argument("--rho0", type=float, default=1000.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--tank-width", type=float, default=None)
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--hydrostatic-init", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    
    for Hdx in sorted(args.resolutions):
        print(f"Running H/dx={Hdx}...", flush=True)
        max_ratio, step = run_diagnostic(args.a, Hdx, args)
        print(f"  Max E/E0={max_ratio:.4f} at step {step}", flush=True)


if __name__ == "__main__":
    main()
