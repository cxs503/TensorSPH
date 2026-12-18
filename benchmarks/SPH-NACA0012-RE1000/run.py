"""Run the SPH-NACA0012-RE1000 benchmark case.

Usage (from the repo root)::

    python benchmarks/SPH-NACA0012-RE1000/run.py --c-over-dx 20 --settle 50 --measure 10

This script runs the NACA0012 airfoil case at Re=1000, AoA=10 deg and compares
the steady lift and drag coefficients with the reference values from Shams et al. (2013).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorsph.naca0012 import Naca0012Config, run_case  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-over-dx", type=int, default=20)
    ap.add_argument("--settle", type=int, default=50)
    ap.add_argument("--measure", type=int, default=10)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ref = json.loads((HERE / "case.json").read_text())
    params = ref["params"]
    ref_values = {r["quantity"]: r["value"] for r in ref["ref"]}
    tolerance = ref["tolerance"]["rel_tol"]

    # Calculate dx from c_over_dx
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
        sound_speed=params["c0"],
        settle_flowthrough=args.settle,
        measure_periods=args.measure,
        device=args.device,
    )

    outdir = Path(args.out) if args.out else HERE
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Running NACA0012 case at Re={cfg.Re}, AoA={cfg.AoA_deg} deg, dx={dx:.4f} m")
    print(f"Domain: Lx={cfg.domain_Lx:.1f} m, Ly={cfg.domain_Ly:.1f} m")
    print(f"Airfoil position: x={cfg.airfoil_x:.1f} m")
    print(f"Settle flowthroughs: {cfg.settle_flowthrough}")
    print(f"Measure periods: {cfg.measure_periods}")

    run = run_case(cfg)

    metrics = {
        "tag": f"c_over_dx_{args.c_over_dx}",
        "dx": cfg.dx,
        "Re": cfg.Re,
        "AoA_deg": cfg.AoA_deg,
        "Cl_avg": run.metrics.get("Cl_avg", 0.0),
        "Cd_avg": run.metrics.get("Cd_avg", 0.0),
        "steps_taken": run.steps_taken,
        "simulated_time_s": run.simulated_time,
        "mass_error_rel": run.mass_error,
        "max_speed": run.max_speed,
        "escaped": run.escaped,
    }

    # Compare with reference values
    ref_Cl = ref_values.get("lift_coefficient_Cl_at_Re1000_AoA10")
    ref_Cd = ref_values.get("drag_coefficient_Cd_at_Re1000_AoA10")

    got_Cl = run.metrics.get("Cl_avg", 0.0)
    got_Cd = run.metrics.get("Cd_avg", 0.0)

    rel_error_Cl = abs(got_Cl - ref_Cl) / abs(ref_Cl) if ref_Cl else float("nan")
    rel_error_Cd = abs(got_Cd - ref_Cd) / abs(ref_Cd) if ref_Cd else float("nan")

    metrics["ref_Cl"] = ref_Cl
    metrics["ref_Cd"] = ref_Cd
    metrics["got_Cl"] = got_Cl
    metrics["got_Cd"] = got_Cd
    metrics["rel_error_Cl"] = rel_error_Cl
    metrics["rel_error_Cd"] = rel_error_Cd
    metrics["pass_Cl"] = rel_error_Cl < tolerance if not math.isnan(rel_error_Cl) else False
    metrics["pass_Cd"] = rel_error_Cd < tolerance if not math.isnan(rel_error_Cd) else False

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # Verdict
    verdict = "PASS" if metrics["pass_Cl"] and metrics["pass_Cd"] else "FAIL"
    verdict_data = {
        "mission_id": "m33116",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "Cl": ref_Cl,
            "Cd": ref_Cd,
        },
        "got": {
            "Cl": got_Cl,
            "Cd": got_Cd,
        },
        "rel_error": {
            "Cl": rel_error_Cl,
            "Cd": rel_error_Cd,
        },
        "tolerance": tolerance,
        "repro_cmd": f"PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/run.py --c-over-dx {args.c_over_dx} --settle {args.settle} --measure {args.measure}",
        "artifacts": [str(outdir / "metrics.json")],
        "notes": f"Verdict: {verdict}. Cl error: {rel_error_Cl:.2%}, Cd error: {rel_error_Cd:.2%}. Tolerance: {tolerance:.0%}."
    }
    (outdir / "verdict.json").write_text(json.dumps(verdict_data, indent=2))
    print(f"Verdict: {verdict}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
