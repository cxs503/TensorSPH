"""Experiment: which solver option restores mechanical-energy conservation?

The B2 dam-break gate (E_k+E_p)/E0 <= 1.05 fails at H/dx=24 (1.0852).  This
script sweeps the solver's free-surface / boundary / compressibility options
and reports the max mechanical-energy ratio for each, so the root cause can be
pinned to a specific operator before the fix is written.

Options swept (all are existing ``Config`` fields, default OFF):
    * density_renormalization   (Shepard kernel-normalised summation density)
    * boundary_consistent_density (Adami wall-density feedback into summation)
    * density_diffusion         (Antuono/Molteni diffusive density term)
    * surface_pressure_closure  (Adami free-surface pressure extrapolation)
    * c0                        (sound speed: 20 / 40 / 60)
    * calibrate_initial_mass    (divide the lattice kernel-sum bias out)

Usage:
    PYTHONPATH=src:. python \
      benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_dsv4/sweep_options.py \
      --resolutions 16 24 --json-out /tmp/sweep.json
"""
from __future__ import annotations

import argparse
import json
import os

from tensorsph.dam_break import DamBreakConfig, run_case


def exact_E0(a: float, rho0: float, g: float) -> float:
    return 2.0 * rho0 * g * a ** 3


def run_one(a: float, Hdx: float, t_end: float, **overrides) -> dict:
    dx = 2.0 * a / float(Hdx)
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
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    run = run_case(cfg)
    E0 = exact_E0(a, cfg.rho0, cfg.gravity)
    ratios = [(ke + pe) / E0 for ke, pe in zip(run.kinetic_energy, run.potential_energy)]
    return {
        "H_over_dx": float(Hdx),
        "max_E_over_E0": max(ratios),
        "E_end_over_E0": ratios[-1],
        "particles": int(run.final_positions.shape[0]),
        "steps": run.steps_taken,
        "elapsed": run.simulated_time,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    args = parser.parse_args()

    a = float(args.a)
    t_end = float(args.t_end)
    E0 = exact_E0(a, 1000.0, 9.81)

    # Baseline (the shipped default).
    experiments = [
        ("baseline", {}),
        ("density_renormalization", {"density_renormalization": True}),
        ("boundary_consistent_density", {"boundary_consistent_density": True}),
        ("density_diffusion_0.1", {"density_diffusion": 0.1}),
        ("density_diffusion_0.5", {"density_diffusion": 0.5}),
        ("surface_pressure_closure", {"surface_pressure_closure": True}),
        ("c0_40", {"sound_speed": 40.0}),
        ("c0_60", {"sound_speed": 60.0}),
        ("calibrate_initial_mass", {"calibrate_initial_mass": True}),
        ("renorm+bc", {"density_renormalization": True,
                       "boundary_consistent_density": True}),
    ]

    print(f"option sweep: a={a} m, t_end={t_end} s, E0={E0:.4f} J/m", flush=True)
    out = []
    for name, overrides in experiments:
        for Hdx in sorted(args.resolutions):
            r = run_one(a, Hdx, t_end, **overrides)
            r["name"] = name
            r["overrides"] = {k: (v if not isinstance(v, float) else v)
                              for k, v in overrides.items()}
            out.append(r)
            print(f"  {name:28s} H/dx={Hdx:g}: max E/E0={r['max_E_over_E0']:.5f} "
                  f"({'PASS' if r['max_E_over_E0'] <= 1.05 else 'FAIL'})",
                  flush=True)

    json_path = args.json_out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sweep.json")
    with open(json_path, "w") as fh:
        json.dump({"E0": E0, "experiments": out}, fh, indent=2)
    print(f"  wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
