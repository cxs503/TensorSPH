#!/usr/bin/env python3
"""Benchmark runner for SPH-1D-CONTACT-DISCONTINUITY.

Runs the 1D contact discontinuity Riemann problem with TensorSPH's compressible
solver and compares the contact position at t=T with the exact solution.

Strategy: The solver's mirror-ghost wall BC creates a spurious stagnation point
for a moving flow (u != 0).  To preserve Galilean invariance, we set the wall
velocities to the bulk velocity u0, so the ghost particles move with the fluid
and exert zero artificial viscosity on the real particles.

Domain: [-50, 50] (contact moves from ~0 to ~1.0, well within the domain).
Wall BC: moving walls at u_wall = u0 (Galilean-invariant mirror).

Note: The SPH grid is not aligned with x=0, so the initial contact position
is at x=-dx/2 (the grid point closest to x=0).  The exact solution assumes
x=0, so we must account for this offset.

Usage:
    python benchmarks/SPH-1D-CONTACT-DISCONTINUITY/run.py [--T T] [--res N] [--h-factor H]
"""
import argparse
import json
import math
import sys
from pathlib import Path

# Ensure we use the local src directory, not the editable installs
local_src = str(Path(__file__).resolve().parent.parent.parent / "src")
if local_src not in sys.path:
    sys.path.insert(0, local_src)

import numpy as np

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


def run_benchmark(T=1.0, res=100, h_factor=2.5, x_contact_0=0.0, u0=1.0):
    """Run the benchmark and return results."""
    # --- Large domain setup ---
    # Use a large domain so the contact never reaches the wall.
    # Contact moves from x_contact_0 to x_contact_0 + u0*T = 1.0.
    # Domain [-50, 50] is more than enough.
    
    x_left = -50.0
    x_right = 50.0
    
    # Parameters
    rho_L = 1.0
    rho_R = 2.0
    p_L = 1.0
    p_R = 1.0
    u_L = u0  # bulk velocity u0
    u_R = u0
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
        alpha_av=1.0,  # Enable artificial viscosity for stability
        beta_av=2.0,
        eta2=0.01,
        alpha_u=0.0,
        cfl=0.15,
        pressure_form="arithmetic",
        max_steps=400000,
        # Galilean-invariant wall BC: walls move with the fluid
        v_wall_L=u0,
        v_wall_R=u0
    )
    
    # Initialize to find the actual initial contact position
    dx = cfg.dx
    N = cfg.n_particles
    x_init = cfg.x_left + (np.arange(N) + 0.5) * dx
    f = 0.5 * (1.0 - np.tanh((x_init - cfg.x_diaphragm) / (cfg.init_smoothing * dx)))
    rho_init = (cfg.rho_R + (cfg.rho_L - cfg.rho_R) * f).astype(np.float64)
    
    # Find the actual initial contact position (steepest gradient)
    dx_grad = np.gradient(x_init)
    drho_grad = np.gradient(rho_init)
    grad = np.abs(drho_grad / dx_grad)
    max_idx = np.argmax(grad)
    x_contact_init_actual = x_init[max_idx]
    
    print(f"Running benchmark: res={res}, T={T}, h_factor={h_factor}")
    print(f"Domain: [{x_left}, {x_right}], x_diaphragm={x_contact_0}")
    print(f"Actual initial contact position: {x_contact_init_actual:.6f}")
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
    
    # Exact contact position (using the actual initial position)
    wp = exact_wave_positions(T, x_contact_init_actual, gamma=gamma, 
                              rho_L=rho_L, p_L=p_L, u_L=u0,
                              rho_R=rho_R, p_R=p_R, u_R=u0)
    x_contact_exact = wp["x_contact"]
    
    # Calculate relative error (use absolute error if exact is close to 0)
    if abs(x_contact_exact) < 1e-10:
        rel_error = abs(x_contact_sph - x_contact_exact)
    else:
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
        "neighbours": result["neighbours"],
        "domain": [x_left, x_right],
        "x_contact_init_actual": x_contact_init_actual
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
