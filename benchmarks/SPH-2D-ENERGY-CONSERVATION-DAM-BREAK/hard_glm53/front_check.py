"""Front-trajectory regression: the patched solver vs the production one.

Runs ``benchmarks/dam_break/run.py`` (the Martin & Moyce front benchmark) with
the hard_glm53 patches installed (KDK leapfrog, XSPH, energy-neutral boundary
projection, delta-SPH density diffusion) and writes the same JSON schema, so
the front trajectories can be compared against the production baseline.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

spec = importlib.util.spec_from_file_location(
    "front_benchmark", os.path.join(ROOT, "benchmarks", "dam_break", "run.py"))
front_bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front_bench)

import tensorsph.dam_break as dam_break  # noqa: E402
import tensorsph.droplet_impact as di  # noqa: E402
import boundary_neutral  # noqa: E402
import euler_xsph_case  # noqa: E402


def install(args):
    if args.xsph > 0.0:
        _orig = euler_xsph_case.run_case_xsph

        def _wrapped(cfg, *a, **kw):
            cfg.xsph_epsilon = args.xsph
            return _orig(cfg, *a, **kw)

        dam_break.run_case = _wrapped
    if args.boundary_fix:
        dam_break.apply_boundary = boundary_neutral.apply_boundary_neutral
        di.apply_boundary = boundary_neutral.apply_boundary_neutral
    if args.density_diffusion:
        _orig_run_one = front_bench.run_one

        def _run_one_dd(dx, args_, sound_speed=None, seconds=None,
                        friction=None):
            # mirror front_bench.run_one but with the diffusive term on
            import math
            import time
            from tensorsph.dam_break import DamBreakConfig
            cfg = DamBreakConfig(
                dx=dx, pool_width=args_.tank_width,
                column_width=args_.column_width,
                sound_speed=(args_.sound_speed if sound_speed is None
                             else sound_speed),
                max_courant=args_.max_courant, device=args_.device,
                wall_friction=(args_.wall_friction if friction is None
                               else friction),
                density_diffusion=args.density_diffusion,
                density_diffusion_form=args.density_diffusion_form,
                adaptive_dt=args_.adaptive_dt)
            cfg.column_height = 2.0 * args_.column_width
            cfg.dt = cfg.dt_from_courant()
            span = args_.seconds if seconds is None else seconds
            cfg.steps = int(round(span / cfg.dt))
            cfg.output_every = max(1, int(round(0.01 / cfg.dt)))
            started = time.perf_counter()
            run = dam_break.run_case(cfg)
            elapsed = time.perf_counter() - started
            samples, hit, _, _ = front_bench.summarise(run, cfg)
            return {
                "dx": dx, "sound_speed": cfg.sound_speed,
                "wall_friction": cfg.wall_friction,
                "density_diffusion": cfg.density_diffusion,
                "dt": cfg.dt, "adaptive_dt": cfg.adaptive_dt,
                "dt_min": run.dt_min, "dt_max": run.dt_max,
                "steps": cfg.steps, "steps_taken": run.steps_taken,
                "simulated_time": run.simulated_time,
                "acoustic_courant": cfg.dt * cfg.sound_speed
                / (cfg.h_factor * cfg.dx),
                "max_acoustic_courant": run.max_acoustic_courant,
                "particles": int(run.final_positions.shape[0]),
                "elapsed_seconds": elapsed,
                "mass_kg": run.mass, "initial_mass_kg": run.initial_mass,
                "final_mass_kg": run.final_mass,
                "mass_drift_kg": run.mass_drift,
                "max_speed": run.max_speed,
                "mach_number": run.max_speed / cfg.sound_speed,
                "max_density_compression": run.max_density_compression,
                "compression_before_wall_impact":
                    run.compression_before_wall_impact,
                "wall_impact_time": run.wall_impact_time,
                "particles_escaping_tank": run.escaped,
                "front_reaches_wall_at": hit,
                "final_front_over_a": (samples[-1]["front_over_a"]
                                       if samples else None),
                "samples": samples, "wall_hit": hit,
            }

        front_bench.run_one = _run_one_dd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="0.02")
    parser.add_argument("--tank-width", type=float, default=2.0)
    parser.add_argument("--column-width", type=float, default=0.2)
    parser.add_argument("--sound-speed", type=float, default=25.0)
    parser.add_argument("--density-diffusion", type=float, default=0.0)
    parser.add_argument("--density-diffusion-form", default="antuono")
    parser.add_argument("--wall-friction", type=float, default=0.0)
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--seconds", type=float, default=0.8)
    parser.add_argument("--xsph", type=float, default=0.0)
    parser.add_argument("--boundary-fix", action="store_true")
    parser.add_argument("--adaptive-dt", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    install(args)

    sizes = [float(s) for s in args.sizes.split(",")]
    results = []
    for dx in sizes:
        item = front_bench.run_one(dx, args)
        results.append(item)
        print(f"dx={dx}: wall_hit={item['wall_hit']} "
              f"mach={item['mach_number']:.3f} "
              f"compression={item['max_density_compression']:.4f}",
              flush=True)
    out = {"benchmark": "dam-break front (patched solver)",
           "patches": {"xsph": args.xsph, "boundary_fix": args.boundary_fix,
                       "density_diffusion": args.density_diffusion,
                       "density_diffusion_form": args.density_diffusion_form,
                       "integrator": "kdk"},
           "results": results}
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as fh:
            import json
            json.dump(out, fh)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
