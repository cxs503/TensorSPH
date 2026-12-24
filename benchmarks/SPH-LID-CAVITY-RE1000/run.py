#!/usr/bin/env python3
"""Benchmark runner for SPH lid-driven cavity at Re=1000.

Compares the ISPH solver's steady-state centreline velocity profiles against
Ghia, Ghia & Shin (1982) reference data.

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-LID-CAVITY-RE1000/run.py --grid 64 --re 1000 --t-end 40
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

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tensorsph.isph_cavity import CavityConfig, run_case


def load_case(path: str = "benchmarks/SPH-LID-CAVITY-RE1000/case.json") -> dict:
    return json.loads(Path(path).read_text())


def extract_quantities(result: dict) -> dict:
    """Extract the four key quantities from the ISPH result."""
    vc = result["vertical_centreline"]  # u(y) at x=0.5
    hc = result["horizontal_centreline"]  # v(x) at y=0.5

    # u_min on vertical centreline
    u_vals = [v["value"] for v in vc]
    u_min = min(u_vals) if u_vals else float("nan")

    # u at geometric centre (y=0.5)
    u_center = float("nan")
    for v in vc:
        if abs(v["coord_over_L"] - 0.5) < 0.02:
            u_center = v["value"]
            break

    # v_max on horizontal centreline
    v_vals = [v["value"] for v in hc]
    v_max = max(v_vals) if v_vals else float("nan")

    # v at geometric centre (x=0.5)
    v_center = float("nan")
    for v in hc:
        if abs(v["coord_over_L"] - 0.5) < 0.02:
            v_center = v["value"]
            break

    return {
        "u_min_on_vertical_centreline": u_min,
        "u_at_geometric_centre_y_0.5": u_center,
        "v_max_on_horizontal_centreline": v_max,
        "v_at_geometric_centre_x_0.5": v_center,
    }


def compute_rms_error(vc: list, hc: list, ref_u: list, ref_v: list) -> float:
    """Compute RMS error over interior points (0.1 to 0.9)."""
    errors = []
    for u_data, v_data in zip(vc, hc):
        y = u_data["coord_over_L"]
        x = v_data["coord_over_L"]
        if 0.1 <= y <= 0.9 and 0.1 <= x <= 0.9:
            err_u = (u_data["value"] - ref_u.get(y, 0)) ** 2
            err_v = (v_data["value"] - ref_v.get(x, 0)) ** 2
            errors.extend([err_u, err_v])
    return math.sqrt(sum(errors) / len(errors)) if errors else float("nan")


def main():
    parser = argparse.ArgumentParser(description="SPH lid-driven cavity benchmark")
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--re", type=float, default=1000.0)
    parser.add_argument("--t-end", type=float, default=40.0)
    parser.add_argument("--h-factor", type=float, default=1.3)
    parser.add_argument("--cfl", type=float, default=0.05)
    parser.add_argument("--viscous-safety", type=float, default=0.125)
    parser.add_argument("--out", default="benchmarks/SPH-LID-CAVITY-RE1000")
    args = parser.parse_args()

    case = load_case()
    ref_map = {r["quantity"]: r["value"] for r in case["ref"]}

    print(f"Running SPH lid-driven cavity: grid={args.grid}, Re={args.re}, t_end={args.t_end}")
    print(f"Reference values: {ref_map}")

    # Create config
    cfg = CavityConfig(
        L=1.0,
        resolution=args.grid,
        viscosity=1.0 * 1.0 / args.re,  # nu = U*L/Re = 1/1000 = 0.001
        U_lid=1.0,
        rho0=1000.0,
        h_factor=args.h_factor,
        cfl=args.cfl,
        viscous_safety=args.viscous_safety,
        t_end=args.t_end,
        t_average=2.0,  # average over last 2 time units
        laplacian_eta=0.1,
    )

    device = torch.device("cpu")
    torch.set_num_threads(8)

    t_start = time.time()
    result = run_case(cfg, device)
    wall_clock = time.time() - t_start

    print(f"Completed: steps={result['steps']}, wall_clock={wall_clock:.1f}s")
    print(f"Final divergence reduction: {result['divergence_reduction']:.4f}")

    # Extract quantities
    got = extract_quantities(result)
    print(f"\nExtracted quantities:")
    for k, v in got.items():
        ref_val = ref_map.get(k, "N/A")
        if isinstance(ref_val, (int, float)) and not math.isnan(v):
            rel_err = abs(v - ref_val) / abs(ref_val) if ref_val != 0 else float("nan")
            status = "PASS" if rel_err <= 0.1 else "FAIL"
            print(f"  {k}: got={v:.6f}, ref={ref_val:.6f}, rel_err={rel_err:.4f} [{status}]")
        else:
            print(f"  {k}: got={v}, ref={ref_val}")

    # Compute RMS error
    vc = result["vertical_centreline"]
    hc = result["horizontal_centreline"]

    # Build reference maps for RMS computation
    ref_u_map = {}
    ref_v_map = {}
    # Ghia et al. data for Re=1000 (from Table I and II)
    # We'll use the full profile from the provenance file if available
    # For now, use the key reference points
    ref_u_map[0.1719] = -0.38289  # u_min
    ref_u_map[0.5] = -0.0608      # u at centre
    ref_v_map[0.1563] = 0.37095   # v_max
    ref_v_map[0.5] = 0.02526      # v at centre

    rms_err = compute_rms_error(vc, hc, ref_u_map, ref_v_map)
    print(f"\nRMS error (interior 0.1-0.9): {rms_err:.6f}")

    # Determine verdict
    tolerance = case["tolerance"]["rel_tol"]
    all_pass = True
    for k, v in got.items():
        ref_val = ref_map.get(k)
        if isinstance(ref_val, (int, float)) and not math.isnan(v):
            rel_err = abs(v - ref_val) / abs(ref_val) if ref_val != 0 else float("nan")
            if rel_err > tolerance:
                all_pass = False

    verdict = "PASS" if all_pass else "FAIL"
    print(f"\nVerdict: {verdict}")

    # Write results
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_data = {
        "mission_id": case["mission_id"],
        "round": 1,
        "case": "SPH-LID-CAVITY-RE1000",
        "params": {
            "grid": args.grid,
            "re": args.re,
            "t_end": args.t_end,
            "h_factor": args.h_factor,
            "cfl": args.cfl,
            "viscous_safety": args.viscous_safety,
        },
        "ref": ref_map,
        "got": got,
        "rel_error": {},
        "rms_error": rms_err,
        "tolerance": tolerance,
        "verdict": verdict,
        "wall_clock_s": wall_clock,
        "steps": result["steps"],
        "divergence_reduction": result["divergence_reduction"],
    }

    for k, v in got.items():
        ref_val = ref_map.get(k)
        if isinstance(ref_val, (int, float)) and not math.isnan(v):
            results_data["rel_error"][k] = abs(v - ref_val) / abs(ref_val) if ref_val != 0 else float("nan")

    (out_dir / "results.json").write_text(json.dumps(results_data, indent=2) + "\n")

    # Write verdict
    verdict_data = {
        "mission_id": case["mission_id"],
        "round": 1,
        "verdict": verdict,
        "ref": ref_map,
        "got": got,
        "rel_error": results_data["rel_error"],
        "tolerance": case["tolerance"],
        "artifacts": ["benchmarks/SPH-LID-CAVITY-RE1000/results.json"],
        "notes": f"Grid {args.grid} run at Re={args.re}. Verdict: {verdict}.",
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict_data, indent=2) + "\n")

    print(f"\nResults written to {out_dir}/")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
