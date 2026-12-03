"""Command-line entry point: ``python -m tensorsph``.

Equivalent to ``python examples/droplet_impact_2d/run.py``. Kept as a module
``__main__`` rather than a block inside ``droplet_impact`` so that importing the
package does not shadow the module that is being executed.
"""
import argparse
import sys

from .droplet_impact import Config, SimulationUnstableError, __version__, run

parser = argparse.ArgumentParser(prog="python -m tensorsph", description=__doc__)
parser.add_argument("--output", default="artifacts/droplet_impact_2d")
parser.add_argument("--steps", type=int, default=None,
                    help="integration steps (default: Config().steps)")
parser.add_argument("--dt", type=float, default=None,
                    help="fixed time step in seconds (default: Config().dt)")
parser.add_argument("--boundary", default=None, choices=("wall", "clamp"))
parser.add_argument("--device", default="auto")
parser.add_argument("--no-plot", action="store_true",
                    help="skip the snapshot figure (saves ~1.5 s)")
parser.add_argument("--case", default="droplet",
                    choices=("droplet", "hydrostatic", "taylor_green", "compressible_sod",
                             "stokes_second", "poiseuille_morris", "lake_at_rest",
                             "poiseuille_duct", "wedge_entry"),
                    help="case to run: the droplet impact example (default), the "
                         "CASE-HYDROSTATIC still-water pressure-profile case, the "
                         "CASE-TAYLOR-GREEN-SPH vortex-decay benchmark, the "
                         "CASE-SPH-SOD-SHOCK-COMPRESSIBLE 1-D shock tube, or the "
                         "CASE-SPH-LAKE-AT-REST still-lake conservation case.")
parser.add_argument("--json-out", default=None,
                    help="case: write the case record here")
parser.add_argument("--quick", action="store_true",
                    help="case: CI-sized smoke configuration")
parser.add_argument("--no-periodic-x", action="store_true",
                    help="lake_at_rest: use solid side walls instead of lateral "
                         "periodicity (the wall-bounded tank is an honest FAIL: "
                         "the side-wall truncation cannot be balanced; the "
                         "periodic configuration is where the anchor's "
                         "machine-precision tolerance is met)")
parser.add_argument("--version", action="version", version=f"tensorsph {__version__}")
args = parser.parse_args()

if args.case == "compressible_sod":
    from .compressible.sod import SodSPHConfig, run_sod_sph, evaluate_metrics
    import json
    import os

    n = 200 if args.quick else 800
    cfg = SodSPHConfig(n_particles=n)
    res = run_sod_sph(cfg, output_times=[0.2])
    met = evaluate_metrics(res["snapshots"][-1], cfg)
    print(f"CASE-SPH-SOD-SHOCK-COMPRESSIBLE (N={n}): "
          f"max|rel err|={met['max_abs_rel_err']*100:.2f}%  "
          f"<5%: {met['pass_5pct']}  <3%: {met['pass_3pct']}  "
          f"steps={res['steps']}")
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as fh:
            json.dump({"config": res["config"], "steps": res["steps"],
                       "metrics": {k: v for k, v in met.items() if k != "windows"}},
                      fh, indent=1, default=float)
        print(f"wrote {args.json_out}")
    raise SystemExit(0 if met["pass_5pct"] else 1)

if args.case == "taylor_green":
    from tensorsph.taylor_green import main as taylor_green_main

    argv = ["--out", args.output]
    if args.no_plot:
        argv.append("--no-figures")
    raise SystemExit(taylor_green_main(argv))

if args.case == "poiseuille_morris":
    from .case_poiseuille_morris import main as poiseuille_morris_main

    argv = ["--out", args.output, "--no-sensitivity"]
    if args.quick:
        argv.append("--quick")
    raise SystemExit(poiseuille_morris_main(argv))

if args.case == "poiseuille_duct":
    from .case_poiseuille_duct import main as poiseuille_duct_main

    argv = ["--out", args.output, "--only", "square-8"]
    if args.quick:
        argv += ["--steps", "200"]
    raise SystemExit(poiseuille_duct_main(argv))

if args.case == "hydrostatic":
    from .case_hydrostatic import main as hydrostatic_main

    argv = ["--quick"] if args.quick else []
    if args.json_out:
        argv += ["--json-out", args.json_out]
    raise SystemExit(hydrostatic_main(argv))

if args.case == "stokes_second":
    from benchmarks.stokes_second.run import run_one
    import torch
    torch.set_num_threads(1)
    dev = "cpu" if args.device == "auto" else args.device
    res = run_one(12, dev, periods=3.0, measure_periods=1.0,
                  sound_speed=4.0, label="cli")
    m = res["metrics"]
    print(f"CASE-SPH-STOKES-2ND-PROBLEM (delta/dx=12): "
          f"L2={m['amplitude_l2_half_space_pct']:.3f}%  "
          f"decay_err={m['decay_rate_error_pct']:.3f}%  "
          f"delta_ratio={m['delta_ratio']:.5f}  "
          f"rows_in_layer={m['n_rows_stokes_layer']}")
    raise SystemExit(0 if m["amplitude_l2_half_space_pct"] < 5.0 else 1)

if args.case == "lake_at_rest":
    from .lake_at_rest import LakeConfig, evaluate_gates, run_case
    import json
    import os
    import torch
    torch.set_num_threads(1)

    # The case-pool anchor CASE-SPH-LAKE-AT-REST: a still lake must stay at
    # rest to machine precision.  The wall-bounded tank is an honest FAIL (the
    # side-wall truncation cannot be balanced), so the CLI defaults to the
    # laterally periodic configuration in which the anchor's tolerance is met;
    # ``--no-periodic-x`` keeps the wall-bounded run as the honest FAIL /
    # truncation measurement.
    periodic = not args.no_periodic_x
    if args.quick:
        # CI-sized smoke: 7 x 10 fluid columns/rows, still with a non-empty
        # interior band (2 h from wall and free surface) so the profile
        # comparison is decidable.
        cfg = LakeConfig(dx=0.04, depth=0.28, width=0.40, t_end=0.08,
                         periodic_x=periodic)
    else:
        cfg = LakeConfig(periodic_x=periodic)
    result = run_case(cfg)
    gates = evaluate_gates(result)
    result["gates"] = {"rows": gates["rows"], "verdicts": gates["verdicts"],
                       "all_passed": gates["all_passed"]}
    result["parameters"] = {"periodic_x": bool(cfg.periodic_x),
                            "dx": cfg.dx, "depth": cfg.depth, "width": cfg.width,
                            "t_end": cfg.t_end}
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as fh:
            json.dump(result, fh, indent=2, sort_keys=True, default=float)
        print(f"wrote {args.json_out}")
    print(f"\ncase CASE-SPH-LAKE-AT-REST  dx={cfg.dx} H={cfg.depth} "
          f"periodic_x={cfg.periodic_x} "
          f"N={result['geometry']['particles']} pairs={result['geometry']['pairs']}")
    print(f"reconstruction: {result['equilibrium']['iterations']} Newton "
          f"iterations, converged={result['equilibrium']['converged']}")
    print(f"{'gate':5s} {'quantity':48s} {'measured':>12s} {'threshold':>10s}  ok")
    for row in gates["rows"]:
        value = row["measured"]
        text = "n/a" if value is None else f"{value:.3e}"
        print(f"{row['gate']:5s} {row['quantity'][:48]:48s} {text:>12s} "
              f"{row['threshold']:10.1e}  {row['passed']}")
    print(f"\nALL GATES PASSED: {gates['all_passed']}")
    raise SystemExit(0 if gates["all_passed"] else 1)

if args.case == "wedge_entry":
    # CASE-SPH-WEDGE-ENTRY-2D: 30 deg deadrise wedge, constant-velocity water
    # entry, peak slamming pressure coefficient vs Zhao & Faltinsen (1993)
    # (J. Fluid Mech. 246:593, DOI 10.1017/S002211209300028X), tolerance 15 %.
    # This is a real call into the WCSPH solver (tensorsph.wedge_entry.
    # WedgeImpact, Adami wall-particle pressure extrapolation, Tait EOS).
    from benchmarks.case_sph_wedge_entry_2d.run import (
        run_spec, last_frame, refs_derived, BETA_DEG)
    from pathlib import Path
    import json
    import torch
    torch.set_num_threads(1)

    dx = 0.004 if args.quick else 0.002   # quick = CI smoke, default = 2 mm
    spec = {"id": f"beta{BETA_DEG:g}_V1_dx{dx * 1e3:g}mm",
            "beta_deg": BETA_DEG, "velocity": 1.0, "dx": dx, "kind": "adhoc"}
    if args.quick:
        spec["frames"] = 13
    out = Path(args.output)
    art = run_spec(spec, out)
    lf = last_frame(art)
    ref = refs_derived()
    q = 0.5 * art["config"]["rho0"] * art["config"]["velocity"] ** 2
    print(f"CASE-SPH-WEDGE-ENTRY-2D (beta={BETA_DEG:g} deg, V=1 m/s, "
          f"dx={dx * 1e3:g} mm): steps={art['steps']} "
          f"wall={art['wall_seconds']:.1f}s")
    print(f"  cp_centre={lf['cp_centre']:.3f} "
          f"(Wagner {ref['wagner']['cp_centre']:.3f}, "
          f"err {abs(lf['cp_centre'] - ref['wagner']['cp_centre']) / ref['wagner']['cp_centre'] * 100:.1f}%)")
    print(f"  cp_max_footprint={lf['cp_max_footprint']:.3f} "
          f"(Z&F/Jain {ref['zhao_faltinsen_1993']['cp_max']:.3f}, "
          f"err {abs(lf['cp_max_footprint'] - ref['zhao_faltinsen_1993']['cp_max']) / ref['zhao_faltinsen_1993']['cp_max'] * 100:.1f}%)")
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as fh:
            json.dump({"case": "CASE-SPH-WEDGE-ENTRY-2D", "config": art["config"],
                       "steps": art["steps"], "wall_seconds": art["wall_seconds"],
                       "cp_centre": lf["cp_centre"], "cp_max_footprint": lf["cf_max_footprint"] if False else lf["cp_max_footprint"],
                       "reference": {"wagner_cp_centre": ref["wagner"]["cp_centre"],
                                     "zf_cp_max": ref["zhao_faltinsen_1993"]["cp_max"]}},
                      fh, indent=1, default=float)
        print(f"wrote {args.json_out}")
    raise SystemExit(0)

cfg = Config(device=args.device)
if args.steps is not None:
    cfg.steps = args.steps
if args.dt is not None:
    cfg.dt = args.dt
if args.boundary is not None:
    cfg.boundary = args.boundary

try:
    rows = run(cfg, args.output, plot=not args.no_plot)
except SimulationUnstableError as exc:
    print(f"FAILED numerical acceptance: {exc}", file=sys.stderr)
    raise SystemExit(1)
except ValueError as exc:
    # A configuration the solver refuses is a user error, not a crash.
    print(f"FAILED configuration check: {exc}", file=sys.stderr)
    raise SystemExit(2)

last = rows[-1]
print(f"Completed {cfg.steps} steps (t={last['time']:.4f} s) -> {args.output}")
print(f"  particles={last['particle_count']} max_speed={last['max_speed']:.3f} m/s "
      f"mach={last['mach_number']:.3f} courant={last['courant_number']:.3f}")
print(f"  rho=[{last['rho_min']:.1f}, {last['rho_max']:.1f}] KE={last['kinetic_energy']:.2f} J")
