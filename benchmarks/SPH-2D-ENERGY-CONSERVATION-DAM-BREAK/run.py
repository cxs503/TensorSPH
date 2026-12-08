"""B2 dam-break total-mechanical-energy conservation benchmark.

A water column of width ``a`` and height ``2a`` is released on a dry bed under
gravity inside a closed tank. The total mechanical energy

    E(t) = E_k(t) + E_p(t),   E_k = 0.5 sum m v^2,   E_p = sum m g y

must never exceed the exact initial value ``E(0) = 2 rho g a^3`` (the column is
at rest at ``t = 0``) by more than the tolerance, and must not decay below the
bounded-loss floor by ``t_end``. In an incompressible, inviscid fluid the
mechanical energy is exactly conserved (the water sloshes forever); a weakly
compressible SPH solver may exchange a small, bounded amount with internal
energy, but it must not *create* energy spuriously.

Gates (predeclared, from ``case.json``):
    * ``max_t E(t)/E(0) <= 1.05``   (no spurious growth, rel_tol = 0.05)
    * ``E(t_end)/E(0) > 0.7``       (bounded physical loss)

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/run.py \
        --a 0.2 --t-end 0.8 --resolutions 16 24

Exit status is non-zero when a gate fails.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

from tensorsph.dam_break import DamBreakConfig, run_case


def exact_E0(a: float, rho0: float, g: float) -> float:
    """Exact initial mechanical energy per unit depth, J/m.

    The column (x in [0,a], y in [0,2a]) is at rest, so E(0) = E_p(0)
    = rho g * a * (2a)^2 / 2 = 2 rho g a^3.
    """
    return 2.0 * rho0 * g * a ** 3


def run_one(a, H_over_dx, args):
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
        wall_friction=0.0,          # free slip: no tangential dissipation
        density_diffusion=0.0,      # off: no artificial density diffusion
        adaptive_dt=False,
        hydrostatic_init=args.hydrostatic_init,
    )
    cfg.dt = cfg.dt_from_courant()
    span = args.t_end
    cfg.steps = int(round(span / cfg.dt))
    # Sample the energy every ~0.001 s so a spike cannot hide between samples.
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    started = time.perf_counter()
    run = run_case(cfg)
    elapsed = time.perf_counter() - started

    E0 = exact_E0(a, args.rho0, args.g)
    samples = []
    for t, ke, pe in zip(run.times, run.kinetic_energy, run.potential_energy):
        E = ke + pe
        samples.append({
            "time": t,
            "kinetic": ke,
            "potential": pe,
            "total": E,
            "E_over_E0": E / E0,
        })
    ratio_series = [s["E_over_E0"] for s in samples]
    max_ratio = max(ratio_series)
    end_ratio = ratio_series[-1]
    # The discrete initial energy (first sample) vs the exact value.
    discrete_E0 = samples[0]["total"]

    gate_upper = max_ratio <= 1.0 + args.rel_tol
    gate_floor = end_ratio > args.floor
    return {
        "H_over_dx": float(H_over_dx),
        "dx": dx,
        "dt": cfg.dt,
        "steps": cfg.steps,
        "steps_taken": run.steps_taken,
        "simulated_time": run.simulated_time,
        "particles": int(run.final_positions.shape[0]),
        "elapsed_seconds": elapsed,
        "E0_exact_J_per_m": E0,
        "E0_discrete_J_per_m": discrete_E0,
        "E0_discrete_over_exact": discrete_E0 / E0,
        "max_E_over_E0": max_ratio,
        "E_end_over_E0": end_ratio,
        "mass_kg": run.mass,
        "final_mass_kg": run.final_mass,
        "mass_drift_kg": run.mass_drift,
        "max_speed": run.max_speed,
        "mach_number": run.max_speed / cfg.sound_speed,
        "max_density_compression": run.max_density_compression,
        "particles_escaping_tank": run.escaped,
        "gate_upper_pass": gate_upper,
        "gate_floor_pass": gate_floor,
        "pass": gate_upper and gate_floor,
        "samples": samples,
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0],
                        help="H/dx values (H = 2a)")
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--nu", type=float, default=1.0e-6)
    parser.add_argument("--rho0", type=float, default=1000.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--tank-width", type=float, default=None,
                        help="default 10a (matches the B2 benchmark tank)")
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--hydrostatic-init", action="store_true",
                        help="initialize the column with the hydrostatic density "
                             "profile (compressed at the floor). Default OFF: the "
                             "energy-conservation gate assumes the incompressible "
                             "limit, where the initial internal energy is zero, so "
                             "the column starts at uniform rho0 (p=0). With the "
                             "hydrostatic profile the Tait-EOS column stores "
                             "E_int(0)=E0/(gamma-1)~17%% of E0, which is released "
                             "as mechanical energy during the break and pushes "
                             "E/E0 above the 1.05 gate even though the total "
                             "energy is conserved.")
    parser.add_argument("--rel-tol", type=float, default=0.05,
                        help="upper gate: max E/E0 <= 1 + rel_tol")
    parser.add_argument("--floor", type=float, default=0.7,
                        help="lower gate: E(t_end)/E0 > floor")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    E0 = exact_E0(args.a, args.rho0, args.g)
    print(f"B2 dam-break energy conservation: a={args.a:g} m, H=2a={2*args.a:g} m, "
          f"c0={args.c0:g} m/s, nu={args.nu:g}, t_end={args.t_end:g} s", flush=True)
    print(f"  exact E(0) = 2 rho g a^3 = {E0:.4f} J/m", flush=True)

    results = []
    all_pass = True
    for Hdx in sorted(args.resolutions):
        item = run_one(args.a, Hdx, args)
        results.append(item)
        all_pass = all_pass and item["pass"]
        print(f"  H/dx={item['H_over_dx']:g} (dx={item['dx']:.5f} m, "
              f"{item['particles']} particles, {item['steps_taken']} steps, "
              f"{item['elapsed_seconds']:.1f} s): "
              f"max E/E0={item['max_E_over_E0']:.4f} "
              f"(gate <= {1+args.rel_tol:.2f}: {'PASS' if item['gate_upper_pass'] else 'FAIL'}), "
              f"E_end/E0={item['E_end_over_E0']:.4f} "
              f"(gate > {args.floor:.2f}: {'PASS' if item['gate_floor_pass'] else 'FAIL'})",
              flush=True)

    out = {
        "code": "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK",
        "params": {
            "a": args.a, "g": args.g, "c0": args.c0, "nu": args.nu,
            "rho0": args.rho0, "t_end": args.t_end,
            "resolutions_H_over_dx": [float(r) for r in args.resolutions],
            "tank_width": (args.tank_width if args.tank_width is not None
                           else 10.0 * args.a),
        },
        "E0_exact_J_per_m": E0,
        "gates": {
            "upper": f"max_t E(t)/E(0) <= {1+args.rel_tol:.2f}",
            "lower": f"E(t_end)/E(0) > {args.floor:.2f}",
        },
        "results": results,
        "pass": all_pass,
    }
    json_path = args.json_out or os.path.join(here, "results.json")
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  wrote {json_path}", flush=True)
    print(f"  OVERALL: {'PASS' if all_pass else 'FAIL'}", flush=True)
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
