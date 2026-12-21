"""Run the B2 energy-conservation benchmark on the *patched* solver.

The production ``rhs`` is monkey-patched at runtime with
``hard_glm53.rhs_variant.rhs_variant`` — a copy of the production operator with
opt-in boundary treatments. Nothing in ``src/`` is modified; with
``--wall-mode adami --wall-body-term`` (the defaults) the variant is bit
identical to the production solver, which the control run pins.

Wall modes
    adami      production Adami eq. 11 extrapolation (control, bit identical)
    mirror     Monaghan ghost reflection: the wall side of a fluid-wall pair
               uses the fluid partner's own p and rho, so the wall is an
               elastic reflector that can neither store nor inject acoustic
               energy (no net work over a run).
    summation  fixed-particle boundary: wall density = kernel sum over the
               fluid + self term, wall pressure from the same Tait EOS — a
               local stiff spring with no patch average and no body term.
    smoothed   production extrapolation followed by a first-order low-pass
               filter (time constant ~1/wall_smooth per step): the lag makes
               the wall a damped, passive reflector.

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/\
hard_glm53/run_fixed.py --a 0.2 --t-end 0.8 --resolutions 16 24 \
        --wall-mode mirror --json-out /tmp/fixed.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from functools import partial

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
ROOT = os.path.dirname(BENCH)

# Import the benchmark entry point (run.py) as a module so the gates, the
# sampling protocol and the JSON schema are *the benchmark's own*, not a copy.
spec = importlib.util.spec_from_file_location(
    "dam_break_benchmark", os.path.join(BENCH, "run.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

import tensorsph.dam_break as dam_break  # noqa: E402
import tensorsph.droplet_impact as di  # noqa: E402
from rhs_variant import rhs_variant  # noqa: E402
import kdk_case  # noqa: E402
import euler_xsph_case  # noqa: E402
import boundary_neutral  # noqa: E402
from tensorsph.wave_flume import xsph_correction  # noqa: E402


def install_patch(wall_mode: str, wall_body_term: bool, wall_smooth: float,
                  wall_pressure_clamp: bool = True,
                  fluid_pressure_clamp: bool = True,
                  fluid_tension: float = 0.0):
    """Replace the rhs used by ``dam_break.run_case`` with the variant.

    ``dam_break`` imported ``rhs`` into its own namespace, so both bindings are
    patched. A single ``wall_state`` dict is shared by every call so the
    ``smoothed`` mode's filter carries across steps.
    """
    wall_state: dict = {}

    def patched(pos, vel, mass, cfg, pairs=None, wall=None, dt=None, **kw):
        return rhs_variant(pos, vel, mass, cfg, pairs=pairs, wall=wall, dt=dt,
                           wall_body_term=wall_body_term, wall_mode=wall_mode,
                           wall_state=wall_state, wall_smooth=wall_smooth,
                           wall_pressure_clamp=wall_pressure_clamp,
                           fluid_pressure_clamp=fluid_pressure_clamp,
                           fluid_tension=fluid_tension)

    dam_break.rhs = patched
    di.rhs = patched
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--nu", type=float, default=1.0e-6)
    parser.add_argument("--rho0", type=float, default=1000.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--tank-width", type=float, default=None)
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--rel-tol", type=float, default=0.05)
    parser.add_argument("--floor", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hydrostatic-init", action="store_true")
    parser.add_argument("--wall-mode", default="adami",
                        choices=["adami", "mirror", "summation", "smoothed"])
    parser.add_argument("--wall-body-term", dest="wall_body_term",
                        action="store_true", default=True)
    parser.add_argument("--no-wall-body-term", dest="wall_body_term",
                        action="store_false")
    parser.add_argument("--wall-smooth", type=float, default=0.2)
    parser.add_argument("--wall-pressure-clamp", dest="wall_pressure_clamp",
                        action="store_true", default=True)
    parser.add_argument("--no-wall-pressure-clamp", dest="wall_pressure_clamp",
                        action="store_false",
                        help="let the rigid-wall pressure go negative during "
                             "rarefaction (elastic reflection); the fluid "
                             "free-surface p>=0 clamp is untouched")
    parser.add_argument("--no-fluid-pressure-clamp", dest="fluid_pressure_clamp",
                        action="store_false",
                        help="allow tensile (negative) fluid Tait pressure: the "
                             "acoustic energy stored in compression can be "
                             "returned through rarefaction instead of being "
                             "truncated by the free-surface p>=0 clamp")
    parser.add_argument("--xsph", type=float, default=0.0,
                        help="XSPH velocity-smoothing epsilon (0 = off)")
    parser.add_argument("--density-diffusion", type=float, default=0.0,
                        help="delta-SPH density diffusion coefficient (0 = off)")
    parser.add_argument("--density-diffusion-form", default="molteni",
                        choices=["molteni", "antuono"])
    parser.add_argument("--boundary-fix", action="store_true",
                        help="energy-neutral position projection at the tank "
                             "boundary (production: unconditional clamp that "
                             "creates PE on floor penetrations)")
    parser.add_argument("--fluid-tension", type=float, default=0.0,
                        help="Pa of bounded tensile allowance in the fluid "
                             "Tait pressure (0 = production p>=0 clamp)")
    parser.add_argument("--integrator", default="symplectic-euler",
                        choices=["symplectic-euler", "kdk"],
                        help="kdk = Monaghan leapfrog (kick-drift-kick), the "
                             "standard second-order SPH integrator; the "
                             "production default is symplectic (semi-implicit) "
                             "Euler")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    install_patch(args.wall_mode, args.wall_body_term, args.wall_smooth,
                  args.wall_pressure_clamp, args.fluid_pressure_clamp,
                  args.fluid_tension)
    if args.integrator == "kdk":
        dam_break.run_case = kdk_case.run_case_kdk
        bench.run_case = kdk_case.run_case_kdk
    if args.xsph > 0.0 and args.integrator == "kdk":
        # XSPH runs inside the kdk loop (see kdk_case.run_case_kdk); the
        # symplectic-Euler loop is the production one and stays untouched.
        _orig_run_case = dam_break.run_case

        def _run_case_xsph(cfg, *a, **kw):
            cfg.xsph_epsilon = args.xsph
            return _orig_run_case(cfg, *a, **kw)

        dam_break.run_case = _run_case_xsph
        bench.run_case = _run_case_xsph
    elif args.xsph > 0.0:
        # XSPH inside a faithful copy of the production symplectic-Euler loop
        # (euler_xsph_case.run_case_xsph); production run_case stays untouched.
        _orig_euler = euler_xsph_case.run_case_xsph

        def _run_case_euler_xsph(cfg, *a, **kw):
            cfg.xsph_epsilon = args.xsph
            return _orig_euler(cfg, *a, **kw)

        dam_break.run_case = _run_case_euler_xsph
        bench.run_case = _run_case_euler_xsph
    if args.boundary_fix:
        dam_break.apply_boundary = boundary_neutral.apply_boundary_neutral
        di.apply_boundary = boundary_neutral.apply_boundary_neutral
    if args.density_diffusion:
        # bench.run_one hard-codes density_diffusion=0.0 in its DamBreakConfig
        # constructor call; wrap it to override the two fields after construction.
        _orig_run_one = bench.run_one

        def run_one_dd(a, H_over_dx, args_):
            import math as _math
            import time as _time
            from tensorsph.dam_break import DamBreakConfig as _C, run_case as _rc
            a = float(a)
            dx = 2.0 * a / float(H_over_dx)
            cfg = _C(dx=dx,
                     pool_width=(args_.tank_width if args_.tank_width is not None
                                 else 10.0 * a),
                     column_width=a, column_height=2.0 * a,
                     sound_speed=args_.c0, rho0=args_.rho0, gravity=args_.g,
                     viscosity=args_.nu, max_courant=args_.max_courant,
                     device=args_.device, wall_friction=0.0,
                     density_diffusion=0.0, adaptive_dt=False,
                     hydrostatic_init=args_.hydrostatic_init)
            cfg.density_diffusion = args.density_diffusion
            cfg.density_diffusion_form = args.density_diffusion_form
            cfg.dt = cfg.dt_from_courant()
            cfg.steps = int(round(args_.t_end / cfg.dt))
            cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
            started = _time.perf_counter()
            run = _rc(cfg)
            elapsed = _time.perf_counter() - started
            E0 = bench.exact_E0(a, args_.rho0, args_.g)
            samples = []
            for t, ke, pe in zip(run.times, run.kinetic_energy,
                                 run.potential_energy):
                E = ke + pe
                samples.append({"time": t, "kinetic": ke, "potential": pe,
                                "total": E, "E_over_E0": E / E0})
            ratio_series = [s_["E_over_E0"] for s_ in samples]
            max_ratio = max(ratio_series)
            end_ratio = ratio_series[-1]
            gate_upper = max_ratio <= 1.0 + args_.rel_tol
            gate_floor = end_ratio > args_.floor
            return {
                "H_over_dx": float(H_over_dx), "dx": dx, "dt": cfg.dt,
                "steps": cfg.steps, "steps_taken": run.steps_taken,
                "simulated_time": run.simulated_time,
                "particles": int(run.final_positions.shape[0]),
                "elapsed_seconds": elapsed,
                "E0_exact_J_per_m": E0,
                "E0_discrete_J_per_m": samples[0]["total"],
                "E0_discrete_over_exact": samples[0]["total"] / E0,
                "max_E_over_E0": max_ratio, "E_end_over_E0": end_ratio,
                "mass_kg": run.mass, "final_mass_kg": run.final_mass,
                "mass_drift_kg": run.mass_drift, "max_speed": run.max_speed,
                "mach_number": run.max_speed / cfg.sound_speed,
                "max_density_compression": run.max_density_compression,
                "particles_escaping_tank": run.escaped,
                "gate_upper_pass": gate_upper, "gate_floor_pass": gate_floor,
                "pass": gate_upper and gate_floor, "samples": samples,
            }

        bench.run_one = run_one_dd

    results = []
    all_pass = True
    for Hdx in sorted(args.resolutions):
        item = bench.run_one(args.a, Hdx, args)
        item["wall_mode"] = args.wall_mode
        item["wall_body_term"] = args.wall_body_term
        item["wall_smooth"] = args.wall_smooth
        item["wall_pressure_clamp"] = args.wall_pressure_clamp
        item["fluid_pressure_clamp"] = args.fluid_pressure_clamp
        item["integrator"] = args.integrator
        item["fluid_tension"] = args.fluid_tension
        item["boundary_fix"] = args.boundary_fix
        item["density_diffusion"] = args.density_diffusion
        item["density_diffusion_form"] = args.density_diffusion_form
        item["xsph"] = args.xsph
        results.append(item)
        all_pass = all_pass and item["pass"]
        print(f"  H/dx={item['H_over_dx']:g}: max E/E0={item['max_E_over_E0']:.4f} "
              f"(gate <= {1+args.rel_tol:.2f}: "
              f"{'PASS' if item['gate_upper_pass'] else 'FAIL'}), "
              f"E_end/E0={item['E_end_over_E0']:.4f} "
              f"(gate > {args.floor:.2f}: "
              f"{'PASS' if item['gate_floor_pass'] else 'FAIL'})", flush=True)

    out = {
        "code": "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK",
        "variant": "hard_glm53/run_fixed.py",
        "params": {
            "a": args.a, "g": args.g, "c0": args.c0, "nu": args.nu,
            "rho0": args.rho0, "t_end": args.t_end,
            "resolutions_H_over_dx": [float(r) for r in args.resolutions],
            "tank_width": (args.tank_width if args.tank_width is not None
                           else 10.0 * args.a),
            "wall_mode": args.wall_mode,
            "wall_body_term": args.wall_body_term,
            "wall_smooth": args.wall_smooth,
            "wall_pressure_clamp": args.wall_pressure_clamp,
            "integrator": args.integrator,
            "fluid_tension": args.fluid_tension,
            "boundary_fix": args.boundary_fix,
            "density_diffusion": args.density_diffusion,
            "density_diffusion_form": args.density_diffusion_form,
            "xsph": args.xsph,
            "fluid_pressure_clamp": args.fluid_pressure_clamp,
        },
        "E0_exact_J_per_m": bench.exact_E0(args.a, args.rho0, args.g),
        "gates": {
            "upper": f"max_t E(t)/E(0) <= {1+args.rel_tol:.2f}",
            "lower": f"E(t_end)/E(0) > {args.floor:.2f}",
        },
        "results": results,
        "pass": all_pass,
    }
    json_path = args.json_out
    if json_path is None:
        json_path = os.path.join(HERE, f"fixed_{args.wall_mode}.json")
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  wrote {json_path}", flush=True)
    print(f"  OVERALL: {'PASS' if all_pass else 'FAIL'}", flush=True)
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
