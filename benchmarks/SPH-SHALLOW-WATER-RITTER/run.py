"""Benchmark runner for SPH-SHALLOW-WATER-RITTER.

Runs the shallow-water dam-break case (Ritter 1892) at multiple resolutions
and compares the front position and depth profile against the exact Ritter
solution.

Usage:
    python benchmarks/SPH-SHALLOW-WATER-RITTER/run.py --resolutions 10 16 24 --t-end 1.5
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import front_x, depth, particle_depth, wave_speed


def interpolate(times, values, query):
    """Linear interpolation of a sampled series."""
    if query <= times[0]:
        return values[0]
    if query >= times[-1]:
        return values[-1]
    for index in range(1, len(times)):
        if times[index] >= query:
            t0, t1 = times[index - 1], times[index]
            v0, v1 = values[index - 1], values[index]
            weight = 0.0 if t1 == t0 else (query - t0) / (t1 - t0)
            return v0 + weight * (v1 - v0)
    return values[-1]


def run_ritter_benchmark(resolutions, t_end, h0=1.0, L_reservoir=10.0, g=9.81,
                         sound_speed=None, device="cpu"):
    """Run the Ritter benchmark at multiple resolutions."""
    results = []
    c0 = wave_speed(h0, g)
    dam_x = L_reservoir  # Dam is at the right end of the reservoir
    
    # Use a sound speed that is 50x the wave speed to keep compressibility low
    # and improve the pressure gradient accuracy at the front.
    if sound_speed is None:
        sound_speed = 50.0 * c0
        
    for h_over_dx in resolutions:
        dx = h0 / h_over_dx
        print(f"\nRunning resolution h/dx={h_over_dx} (dx={dx:.4f} m, c0={c0:.3f}, sound_speed={sound_speed:.3f})...", flush=True)
        
        # Configure solver
        cfg = DamBreakConfig(
            dx=dx,
            column_width=L_reservoir,
            column_height=h0,
            tank_height=h0 + 0.5,  # Ensure column fits
            pool_width=L_reservoir + 2 * 2 * c0 * t_end,  # Large enough tank
            pool_depth=h0 + 0.5,
            sound_speed=sound_speed,
            max_courant=0.3,
            device=device,
            wall_friction=0.0,  # Frictionless bed
            hydrostatic_init=True,  # Use hydrostatic initialization for better pressure gradient
            # Enable Transport Velocity Correction (TVC) to improve pressure
            # gradient accuracy at the free surface and dry front.
            tvc_every=1,
            # Enable particle shifting to improve kernel support near the front.
            shift_every=10,
            shift_strength=1.0,
            shift_limit=0.25,
        )
        # Calculate dt and steps
        dt = cfg.dt_from_courant()
        cfg.dt = dt
        cfg.steps = int(round(t_end / dt))
        cfg.output_every = max(1, int(0.01 / dt))
        
        # Run
        start = time.perf_counter()
        run = run_case(cfg)
        elapsed = time.perf_counter() - start
        
        print(f"  Completed in {elapsed:.1f}s, {run.steps_taken} steps, {run.final_positions.shape[0]} particles", flush=True)
        
        # Extract front position at t_measure times
        t_measure = [0.5, 1.0, 1.5]
        front_at_times = {}
        for t in t_measure:
            if run.times and run.front:
                front_at_times[t] = interpolate(run.times, run.front, t)
            else:
                front_at_times[t] = None
        
        # Extract depth profile at t_end
        final_pos = run.final_positions
        # Measure depth at dam_x
        bin_width = dx * 2  # Bin width for depth measurement
        x_centres, depths = particle_depth(final_pos, dx, bin_width, lo=dam_x - 0.5, hi=dam_x + 0.5)
        
        # Depth at dam (x = dam_x)
        # Find the bin closest to dam_x
        if len(x_centres) > 0:
            idx = torch.argmin(torch.abs(x_centres - dam_x))
            depth_at_dam = depths[idx].item()
        else:
            depth_at_dam = None
            
        # Ritter reference
        ritter_front_t1 = front_x(1.0, h0, dam_x=dam_x, gravity=g) - dam_x  # Relative to dam
        ritter_depth_dam = 4.0 / 9.0 * h0
        
        # Calculate errors
        errors = {}
        if front_at_times.get(1.0) is not None:
            got_front_t1 = front_at_times[1.0] - dam_x  # Relative to dam
            ref_front_t1 = ritter_front_t1
            errors["front_position_at_t_1"] = {
                "ref": ref_front_t1,
                "got": got_front_t1,
                "rel_error": abs(got_front_t1 - ref_front_t1) / ref_front_t1 if ref_front_t1 > 0 else None
            }
            
        if depth_at_dam is not None:
            errors["depth_at_dam"] = {
                "ref": ritter_depth_dam,
                "got": depth_at_dam,
                "rel_error": abs(depth_at_dam - ritter_depth_dam) / ritter_depth_dam if ritter_depth_dam > 0 else None
            }
            
        results.append({
            "h_over_dx": h_over_dx,
            "dx": dx,
            "elapsed_seconds": elapsed,
            "particles": int(run.final_positions.shape[0]),
            "steps_taken": run.steps_taken,
            "front_at_times": {str(k): v for k, v in front_at_times.items()},
            "depth_at_dam": depth_at_dam,
            "errors": errors,
            # Do not save final positions to keep the file small
            "final_positions": None,
        })
        
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", nargs="+", type=int, default=[10, 16, 24],
                        help="Resolution levels (h/dx)")
    parser.add_argument("--t-end", type=float, default=1.5,
                        help="End time of simulation")
    parser.add_argument("--device", default="cpu",
                        help="Device to run on (cpu/cuda)")
    parser.add_argument("--json-out", default=None,
                        help="Output JSON file path")
    args = parser.parse_args()
    
    results = run_ritter_benchmark(
        resolutions=args.resolutions,
        t_end=args.t_end,
        device=args.device
    )
    
    # Save results
    out_path = args.json_out or "benchmarks/SPH-SHALLOW-WATER-RITTER/results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}", flush=True)
    
    # Print summary
    print("\n=== Summary ===", flush=True)
    for r in results:
        print(f"h/dx={r['h_over_dx']}: front_t1_err={r['errors'].get('front_position_at_t_1', {}).get('rel_error', 'N/A')}, "
              f"depth_dam_err={r['errors'].get('depth_at_dam', {}).get('rel_error', 'N/A')}", flush=True)


if __name__ == "__main__":
    main()
