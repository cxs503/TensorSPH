#!/usr/bin/env python3
"""Benchmark runner for SPH-1D-CONTACT-DISCONTINUITY.

Runs the 1D contact discontinuity Riemann problem with TensorSPH's compressible
solver and compares the contact position at t=T with the exact solution.

Usage:
    python benchmarks/SPH-1D-CONTACT-DISCONTINUITY/run.py [--T T] [--res N] [--h-factor H]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorsph.compressible.sod import SodSPHConfig, run_sod_sph, exact_wave_positions


def find_contact_position(x, rho):
    """Find the contact position as the location of the steepest density gradient."""
    # Compute gradient
    dx = np.gradient(x)
    drho = np.gradient(rho)
    grad = np.abs(drho / dx)
    
    # Find the index of the maximum gradient
    max_idx = np.argmax(grad)
    
    # Return the position
    return x[max_idx]


def run_benchmark(T=1.0, res=100, h_factor=2.5, x_contact_0=0.0):
    """Run the benchmark and return results."""
    # Domain
    x_left = -1.0
    x_right = 1.0
    
    # Parameters
    rho_L = 1.0
    rho_R = 2.0
    p_L = 1.0
    p_R = 1.0
    u_L = 1.0
    u_R = 1.0
    gamma = 1.4
    
    # Create configuration
    cfg = SodSPHConfig(
        n_particles=res,
        x_left=x_left,
        x_right=x_right,
        x_diaphragm=x_contact_0,
        gamma=gamma,
        rho_L=rho_L,
        p_L=p_L,
        u_L=u_L,
        rho_R=rho_R,
        p_R=p_R,
        u_R=u_R,
        t_end=T,
        h_factor=h_factor,
        init_smoothing=1.5,
        alpha_av=0.0,
        beta_av=0.0,
        eta2=0.01,
        alpha_u=0.0,
        cfl=0.15,
        pressure_form="arithmetic",
        max_steps=400000
    )
    
    print(f"Running benchmark: res={res}, T={T}, h_factor={h_factor}")
    print(f"Domain: [{x_left}, {x_right}], x_contact_0={x_contact_0}")
    print(f"Left state: rho={rho_L}, p={p_L}, u={u_L}")
    print(f"Right state: rho={rho_R}, p={p_R}, u={u_R}")
    
    # Run simulation
    result = run_sod_sph(cfg, output_times=[T])
    
    # Get final snapshot
    snapshot = result["snapshots"][-1]
    x = snapshot["x"]
    rho = snapshot["rho"]
    
    # Find contact position
    x_contact_sph = find_contact_position(x, rho)
    
    # Exact contact position
    wp = exact_wave_positions(T, x_contact_0, gamma=gamma, 
                              rho_L=rho_L, p_L=p_L, u_L=u_L,
                              rho_R=rho_R, p_R=p_R, u_R=u_R)
    x_contact_exact = wp["x_contact"]
    
    # Calculate relative error
    rel_error = abs(x_contact_sph - x_contact_exact) / abs(x_contact_exact)
    
    # Print results
    print(f"\nResults:")
    print(f"  Exact contact position: {x_contact_exact:.6f}")
    print(f"  SPH contact position:   {x_contact_sph:.6f}")
    print(f"  Relative error:         {rel_error:.6f}")
    print(f"  Tolerance (2%):         0.02")
    print(f"  Verdict:                {'PASS' if rel_error <= 0.02 else 'FAIL'}")
    
    # Save results
    results = {
        "T": T,
        "res": res,
        "h_factor": h_factor,
        "x_contact_exact": x_contact_exact,
        "x_contact_sph": x_contact_sph,
        "rel_error": rel_error,
        "tolerance": 0.02,
        "verdict": "PASS" if rel_error <= 0.02 else "FAIL",
        "steps": result["steps"],
        "t_final": result["t_final"],
        "energy_rel_change": result["energy_rel_change"],
        "neighbours": result["neighbours"]
    }
    
    # Save to file
    output_dir = Path(__file__).parent
    results_file = output_dir / "results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_file}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SPH-1D-CONTACT-DISCONTINUITY benchmark")
    parser.add_argument("--T", type=float, default=1.0, help="Final time")
    parser.add_argument("--res", type=int, default=100, help="Number of particles")
    parser.add_argument("--h-factor", type=float, default=2.5, help="Smoothing length factor")
    args = parser.parse_args()
    
    run_benchmark(T=args.T, res=args.res, h_factor=args.h_factor)
