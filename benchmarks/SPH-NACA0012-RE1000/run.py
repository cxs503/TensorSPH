"""Run the SPH-NACA0012-RE1000 benchmark case.

Usage (from the repo root)::

    PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/run.py \
        --c-over-dx 20 --settle 50 --measure 10 \
        --out benchmarks/SPH-NACA0012-RE1000/out

The case is integrated in chunks on the cluster: pass ``--max-steps N`` to stop
after N steps, which writes ``<out>/checkpoint.pt``; a following invocation
with ``--resume`` continues from that checkpoint and keeps the force samples.
The verdict file is only written (or rewritten) once the full
``settle + measure`` window has been simulated.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorsph.naca0012 import Naca0012Config, run_case  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-over-dx", type=int, default=20)
    ap.add_argument("--settle", type=float, default=50.0,
                    help="chord transit times (c/U) before the measurement window")
    ap.add_argument("--measure", type=float, default=10.0,
                    help="chord transit times (c/U) averaged over")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--flow-driver", action="store_true",
                    help="hold the mean streamwise velocity at U (constant-mass-flow "
                         "periodic channel); off = no momentum source")
    ap.add_argument("--flow-tau", type=float, default=1.0,
                    help="relaxation time [s] of the flow driver")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after this many *additional* steps (0 = full run)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/checkpoint.pt if it exists")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--mission-id", default="m33216")
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--c0", type=float, default=None,
                    help="override sound speed c0 from case.json")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    ref = json.loads((HERE / "case.json").read_text())
    params = ref["params"]
    ref_values = {r["quantity"]: r["value"] for r in ref["ref"]}
    tolerance = ref["tolerance"]["rel_tol"]

    c = params["c"]
    dx = c / args.c_over_dx
    cfg = Naca0012Config(
        U=params["U"],
        c=c,
        Re=params["Re"],
        nu=params["nu"],
        rho0=params["rho0"],
        AoA_deg=params["AoA_deg"],
        domain_Lx_over_c=params["domain_Lx_over_c"],
        domain_Ly_over_c=params["domain_Ly_over_c"],
        airfoil_x_over_c=params["airfoil_x_over_c"],
        dx=dx,
        sound_speed=args.c0 if args.c0 is not None else params["c0"],
        settle_flowthrough=args.settle,
        measure_periods=args.measure,
        device=args.device,
        target_mean_u=params["U"] if args.flow_driver else 0.0,
        flow_relax_time=args.flow_tau,
    )

    outdir = Path(args.out) if args.out else HERE / "out"
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt) if args.ckpt else outdir / "checkpoint.pt"

    state = None
    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    print(f"NACA0012 Re={cfg.Re} AoA={cfg.AoA_deg} deg dx={dx:.4f} (c/dx={args.c_over_dx})")
    print(f"domain Lx={cfg.domain_Lx} Ly={cfg.domain_Ly}, airfoil at x={cfg.airfoil_x}")
    print(f"dt={cfg.dt:.6g} t_settle={cfg.t_settle} t_end={cfg.t_end} "
          f"steps_total={int(round(cfg.t_end / cfg.dt))}")
    if state is not None:
        print(f"resuming from step {state['step']} ({len(state.get('samples', []))} samples)")

    run = run_case(cfg, max_steps=args.max_steps or None, state=state,
                   ckpt_path=str(ckpt_path), ckpt_every=args.ckpt_every)
    wall = time.time() - t0

    torch.save(run.checkpoint, ckpt_path)
    m = run.metrics
    n_total_steps = int(round(cfg.t_end / cfg.dt))
    completed = run.steps_taken >= n_total_steps

    metrics = {
        "mission_id": args.mission_id,
        "tag": f"c_over_dx_{args.c_over_dx}",
        "dx": dx,
        "Re": cfg.Re,
        "AoA_deg": cfg.AoA_deg,
        "c0": cfg.sound_speed,
        "dt": cfg.dt,
        "steps_total": n_total_steps,
        "steps_taken": run.steps_taken,
        "simulated_time_s": run.simulated_time,
        "t_settle": cfg.t_settle,
        "t_end": cfg.t_end,
        "window_complete": completed,
        "n_samples": m["n_samples"],
        "n_fluid": m["n_fluid"],
        "n_wall": m["n_wall"],
        "n_airfoil_wall": m["n_airfoil_wall"],
        "mean_u": m.get("mean_u"),
        "flow_driver": bool(args.flow_driver),
        "mass_error_rel": run.mass_error,
        "max_mach": m["max_mach"],
        "rho_min_over_rho0": m["rho_min_over_rho0"],
        "rho_max_over_rho0": m["rho_max_over_rho0"],
        "escaped": run.escaped,
        "wall_clock_s": wall,
        "Cl_avg": m["Cl_avg"],
        "Cd_avg": m["Cd_avg"],
        "Cl_std": m["Cl_std"],
        "Cd_std": m["Cd_std"],
        "Cl_first_half": m.get("Cl_first_half"),
        "Cl_second_half": m.get("Cl_second_half"),
        "Cd_first_half": m.get("Cd_first_half"),
        "Cd_second_half": m.get("Cd_second_half"),
        "window_stationarity_rel": m["window_stationarity_rel"],
    }

    if run.times:
        np.savez(outdir / "force_history.npz",
                 t=np.asarray(run.times, dtype=np.float64),
                 Cl=np.asarray(run.lift_coeff, dtype=np.float64),
                 Cd=np.asarray(run.drag_coeff, dtype=np.float64))

    ref_Cl = ref_values["lift_coefficient_Cl_at_Re1000_AoA10"]
    ref_Cd = ref_values["drag_coefficient_Cd_at_Re1000_AoA10"]
    got_Cl = m["Cl_avg"]
    got_Cd = m["Cd_avg"]
    rel_error_Cl = abs(got_Cl - ref_Cl) / abs(ref_Cl) if not math.isnan(got_Cl) else float("nan")
    rel_error_Cd = abs(got_Cd - ref_Cd) / abs(ref_Cd) if not math.isnan(got_Cd) else float("nan")
    metrics.update({
        "ref_Cl": ref_Cl, "ref_Cd": ref_Cd,
        "got_Cl": got_Cl, "got_Cd": got_Cd,
        "rel_error_Cl": rel_error_Cl, "rel_error_Cd": rel_error_Cd,
    })
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    if completed:
        verdict = "PASS" if (rel_error_Cl < tolerance and rel_error_Cd < tolerance) else "FAIL"
        headline = (
            f"{verdict}: Cl={got_Cl:.4f} vs ref {ref_Cl} (rel err {rel_error_Cl:.1%}); "
            f"Cd={got_Cd:.4f} vs ref {ref_Cd} (rel err {rel_error_Cd:.1%}) "
            f"at c/dx={args.c_over_dx}, Re={cfg.Re:.0f}, AoA={cfg.AoA_deg} deg"
        )
        verdict_data = {
            "mission_id": args.mission_id,
            "round": args.round,
            "verdict": verdict,
            "headline": headline,
            "ref": {"Cl": ref_Cl, "Cd": ref_Cd},
            "got": {
                "Cl": got_Cl, "Cd": got_Cd,
                "Cl_std": m["Cl_std"], "Cd_std": m["Cd_std"],
                "Cl_first_half": m.get("Cl_first_half"),
                "Cl_second_half": m.get("Cl_second_half"),
                "Cd_first_half": m.get("Cd_first_half"),
                "Cd_second_half": m.get("Cd_second_half"),
            },
            "rel_error": {"Cl": rel_error_Cl, "Cd": rel_error_Cd},
            "tolerance": tolerance,
            "tolerance_quantity": ref["tolerance"]["quantity"],
            "params": {
                "c_over_dx": args.c_over_dx, "dx": dx, "dt": cfg.dt,
                "Re": cfg.Re, "AoA_deg": cfg.AoA_deg, "c0": cfg.sound_speed,
                "settle_flowthroughs": args.settle, "measure_transits": args.measure,
                "steps_taken": run.steps_taken,
                "flow_driver": bool(args.flow_driver),
                "mean_u": m.get("mean_u"),
                "n_fluid": m["n_fluid"], "n_airfoil_wall": m["n_airfoil_wall"],
            },
            "stability": {
                "max_mach": m["max_mach"],
                "rho_min_over_rho0": m["rho_min_over_rho0"],
                "rho_max_over_rho0": m["rho_max_over_rho0"],
                "escaped": run.escaped,
                "window_stationarity_rel": m["window_stationarity_rel"],
            },
            "repro_cmd": (
                f"PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/run.py "
                f"--c-over-dx {args.c_over_dx} --settle {args.settle:g} "
                f"--measure {args.measure:g} --out {outdir}"
                + (" --flow-driver" if args.flow_driver else "")
            ),
            "artifacts": [str(outdir / "metrics.json"),
                          str(outdir / "force_history.npz")],
            "notes": (
                "Force from the sum of the fluid-on-wall reaction (rhs split=True) over the "
                "rotated NACA0012 wall particles; drag along +x, lift along +y, normalised by "
                "0.5 rho0 U^2 c. Time average over the measurement window with half-window "
                "stationarity check. Geometry, boundary conditions and lattice mass are "
                "described in src/tensorsph/naca0012.py."
            ),
        }
        (outdir / "verdict.json").write_text(json.dumps(verdict_data, indent=2))
        print(f"Verdict: {verdict}")
    else:
        print(f"INCOMPLETE: step {run.steps_taken}/{n_total_steps}; checkpoint written to {ckpt_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
