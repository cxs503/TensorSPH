"""Controlled ablations for the Hard-H8 dam-break energy case.

This isolated diagnostic imports the public ``DamBreakConfig``/``run_case``
API.  It does not patch or rewrite production source files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from tensorsph.dam_break import DamBreakConfig, run_case
from energy_fix import artificial_viscosity


VARIANTS = (
    "baseline",
    "dt_half",
    "no_visc",
    "no_cache",
    "tank_width_4m",
    "boundary_consistent_density",
    "c0_40",
    "compression_free_surface",
    "av_0_003",
)


def make_cfg(a: float, hdx: float, t_end: float, variant: str) -> DamBreakConfig:
    dx = 2.0 * a / hdx
    cfg = DamBreakConfig(
        dx=dx,
        pool_width=10.0 * a,
        column_width=a,
        column_height=2.0 * a,
        sound_speed=20.0,
        rho0=1000.0,
        gravity=9.81,
        viscosity=1.0e-6,
        max_courant=0.3,
        device="cpu",
        wall_friction=0.0,
        density_diffusion=0.0,
        adaptive_dt=False,
        hydrostatic_init=False,
    )
    if variant == "dt_half":
        cfg.max_courant = 0.15
    elif variant == "no_visc":
        cfg.viscosity = 0.0
    elif variant == "no_cache":
        cfg.pair_skin_factor = 0.0
    elif variant == "tank_width_4m":
        cfg.pool_width = 4.0
    elif variant == "boundary_consistent_density":
        cfg.boundary_consistent_density = True
    elif variant == "c0_40":
        cfg.sound_speed = 40.0
    elif variant == "compression_free_surface":
        cfg.density_regularization = "compression"
        cfg.compression_regularization_rule = "free_surface"
    elif variant not in {"baseline", "av_0_003"}:
        raise ValueError(f"unknown variant {variant!r}")
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    return cfg


def run_variant(a: float, hdx: float, t_end: float, variant: str) -> dict:
    cfg = make_cfg(a, hdx, t_end, variant)
    started = time.perf_counter()
    av_alpha = 0.003 if variant == "av_0_003" else 0.0
    with artificial_viscosity(av_alpha):
        run = run_case(cfg)
    elapsed = time.perf_counter() - started
    e0 = 2.0 * cfg.rho0 * cfg.gravity * a**3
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
    return {
        "variant": variant,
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
        "max_density_compression": run.max_density_compression,
        "wall_impact_time": run.wall_impact_time,
        "escaped": run.escaped,
        "pair_rebuilds": run.rebuilds,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    parser.add_argument("--variants", nargs="+", default=["baseline"], choices=VARIANTS)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    results = []
    for variant in args.variants:
        for hdx in args.resolutions:
            print(f"running {variant} H/dx={hdx:g}", flush=True)
            row = run_variant(args.a, hdx, args.t_end, variant)
            results.append(row)
            print(
                f"  max E/E0={row['max_E_over_E0']:.6f} at "
                f"t={row['time_of_max_E']:.3f}, end={row['E_end_over_E0']:.6f}, "
                f"front={row['front_end_m']:.6f}, wall={row['wall_impact_time']}",
                flush=True,
            )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
