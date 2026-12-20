"""Reproduce and verify the Hard-H8 dam-break energy fix.

Examples
--------
Baseline only (the production behaviour)::

    PYTHONPATH=src:. python \
      benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_step5/run.py \
      --mode baseline --json-out /tmp/hard_step5_baseline.json

Fixed run plus front-regression check::

    PYTHONPATH=src:. python \
      benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_step5/run.py \
      --mode both --resolutions 16 24 --every-step \
      --json-out artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/step5/final.json

The production benchmark files and solver defaults are never modified.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from tensorsph.dam_break import DamBreakConfig, run_case
from fixed_run import run_case_fixed


def exact_E0(a: float, rho0: float, g: float) -> float:
    """Exact initial potential energy of the rectangular column, J/m."""
    return 2.0 * rho0 * g * a**3


def make_cfg(args, hdx: float) -> DamBreakConfig:
    a = float(args.a)
    dx = 2.0 * a / float(hdx)
    cfg = DamBreakConfig(
        dx=dx,
        pool_width=(args.tank_width if args.tank_width is not None else 10.0 * a),
        column_width=a,
        column_height=2.0 * a,
        sound_speed=args.c0,
        rho0=args.rho0,
        gravity=args.g,
        viscosity=args.nu,
        max_courant=args.max_courant,
        pair_skin_factor=args.pair_skin_factor,
        device="cpu",
        wall_friction=0.0,
        density_diffusion=0.0,
        adaptive_dt=False,
        hydrostatic_init=False,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(args.t_end / cfg.dt))
    cfg.output_every = 1 if args.every_step else max(1, int(round(args.sample_dt / cfg.dt)))
    return cfg


def run_one(args, hdx: float, mode: str) -> dict:
    cfg = make_cfg(args, hdx)
    started = time.perf_counter()
    if mode == "baseline":
        run = run_case(cfg)
    else:
        run = run_case_fixed(cfg, av_alpha=args.av_alpha)
    elapsed = time.perf_counter() - started
    e0 = exact_E0(args.a, args.rho0, args.g)
    samples = [
        {
            "time": float(t),
            "front": float(front),
            "kinetic": float(ke),
            "potential": float(pe),
            "total": float(ke + pe),
            "E_over_E0": float((ke + pe) / e0),
        }
        for t, front, ke, pe in zip(
            run.times, run.front, run.kinetic_energy, run.potential_energy
        )
    ]
    peak = max(samples, key=lambda row: row["E_over_E0"])
    upper_pass = peak["E_over_E0"] <= 1.0 + args.rel_tol
    floor_pass = samples[-1]["E_over_E0"] > args.floor
    return {
        "mode": mode,
        "H_over_dx": float(hdx),
        "dx": cfg.dx,
        "dt": cfg.dt,
        "steps": cfg.steps,
        "steps_taken": run.steps_taken,
        "simulated_time": run.simulated_time,
        "particles": int(run.final_positions.shape[0]),
        "elapsed_seconds": elapsed,
        "E0_exact_J_per_m": e0,
        "E0_discrete_J_per_m": samples[0]["total"],
        "E0_discrete_over_exact": samples[0]["total"] / e0,
        "max_E_over_E0": peak["E_over_E0"],
        "time_of_max_E": peak["time"],
        "E_end_over_E0": samples[-1]["E_over_E0"],
        "front_end_m": samples[-1]["front"],
        "mass_kg": run.initial_mass,
        "final_mass_kg": run.final_mass,
        "mass_drift_kg": run.mass_drift,
        "max_speed": run.max_speed,
        "mach_number": run.max_speed / cfg.sound_speed,
        "max_density_compression": run.max_density_compression,
        "max_acoustic_courant": run.max_acoustic_courant,
        "wall_impact_time": run.wall_impact_time,
        "escaped": run.escaped,
        "pair_rebuilds": run.rebuilds,
        "gate_upper_pass": upper_pass,
        "gate_floor_pass": floor_pass,
        "energy_pass": upper_pass and floor_pass,
        "samples": samples,
    }


def front_regression(baseline: dict, fixed: dict, a: float, tol: float) -> dict:
    if len(baseline["samples"]) != len(fixed["samples"]):
        raise ValueError("baseline and fixed runs must use identical output times")
    diffs = [
        f["front"] - b["front"]
        for b, f in zip(baseline["samples"], fixed["samples"])
    ]
    max_abs = max(abs(d) for d in diffs)
    max_index = max(range(len(diffs)), key=lambda i: abs(diffs[i]))
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    end_abs = abs(diffs[-1])
    return {
        "metric": "max_abs_front_difference",
        "max_abs_difference_m": max_abs,
        "max_abs_difference_over_a": max_abs / a,
        "time_of_max_difference": baseline["samples"][max_index]["time"],
        "rmse_m": rmse,
        "end_abs_difference_m": end_abs,
        "threshold_m": tol,
        "threshold_over_a": tol / a,
        "pass": max_abs <= tol and end_abs <= tol,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    parser.add_argument("--mode", choices=["baseline", "fixed", "both"], default="both")
    parser.add_argument("--av-alpha", type=float, default=0.003)
    parser.add_argument("--front-tol", type=float, default=0.03)
    parser.add_argument("--rel-tol", type=float, default=0.05)
    parser.add_argument("--floor", type=float, default=0.7)
    parser.add_argument("--sample-dt", type=float, default=0.001)
    parser.add_argument("--every-step", action="store_true")
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--nu", type=float, default=1.0e-6)
    parser.add_argument("--rho0", type=float, default=1000.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--pair-skin-factor", type=float, default=0.25)
    parser.add_argument("--tank-width", type=float, default=None)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    modes = ["baseline", "fixed"] if args.mode == "both" else [args.mode]
    results = []
    for mode in modes:
        for hdx in sorted(args.resolutions):
            print(f"running {mode} H/dx={hdx:g}", flush=True)
            row = run_one(args, hdx, mode)
            results.append(row)
            print(
                f"  max E/E0={row['max_E_over_E0']:.6f} at t={row['time_of_max_E']:.6f}, "
                f"end={row['E_end_over_E0']:.6f}, front={row['front_end_m']:.6f}, "
                f"energy={'PASS' if row['energy_pass'] else 'FAIL'}",
                flush=True,
            )

    regressions = {}
    if args.mode == "both":
        for hdx in sorted(args.resolutions):
            baseline = next(
                r for r in results if r["mode"] == "baseline" and r["H_over_dx"] == hdx
            )
            fixed = next(
                r for r in results if r["mode"] == "fixed" and r["H_over_dx"] == hdx
            )
            regressions[str(hdx)] = front_regression(
                baseline, fixed, args.a, args.front_tol
            )

    energy_ok = all(r["energy_pass"] for r in results if r["mode"] == "fixed") if args.mode != "baseline" else all(r["energy_pass"] for r in results)
    front_ok = all(r["pass"] for r in regressions.values())
    overall = energy_ok and front_ok
    out = {
        "code": "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK-HARD-STEP5",
        "params": {
            "a": args.a,
            "g": args.g,
            "c0": args.c0,
            "nu": args.nu,
            "rho0": args.rho0,
            "t_end": args.t_end,
            "resolutions_H_over_dx": sorted(args.resolutions),
            "tank_width": args.tank_width if args.tank_width is not None else 10.0 * args.a,
            "max_courant": args.max_courant,
            "pair_skin_factor": args.pair_skin_factor,
            "sample_dt": None if args.every_step else args.sample_dt,
            "av_alpha": args.av_alpha,
        },
        "E0_exact_J_per_m": exact_E0(args.a, args.rho0, args.g),
        "gates": {
            "upper": f"max_t E(t)/E0 <= {1.0 + args.rel_tol:.2f}",
            "lower": f"E(t_end)/E0 > {args.floor:.2f}",
            "front_regression": f"max_abs_front_difference <= {args.front_tol:g} m",
        },
        "results": results,
        "front_regressions": regressions,
        "energy_pass": energy_ok,
        "front_pass": front_ok,
        "pass": overall,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.json_out}", flush=True)
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}", flush=True)
    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()
