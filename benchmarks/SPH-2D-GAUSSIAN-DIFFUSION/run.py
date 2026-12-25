#!/usr/bin/env python3
"""SPH-2D-GAUSSIAN-DIFFUSION benchmark runner.

Runs the 2D diffusion of a Gaussian blob using the TensorSPH conduction operator,
compares peak concentration and variance at t=T against the exact heat-equation
solution, and writes verdict.json.
"""
import torch
import math
import json
import sys
import os
import argparse

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from tensorsph.heat_conduction_2d import conduction_rhs_2d, pair_geometry_2d, lattice_diffusion_factor_2d

def run_case(D, T, C0, sigma0, dx, device="cpu"):
    domain_len = 4.0  # [-2, 2]
    nx = int(round(domain_len / dx))
    if nx % 2 != 0:
        nx += 1
    dx = domain_len / nx
    h = 1.3 * dx
    eta_factor = 0.01

    # Grid
    x = torch.linspace(-domain_len/2 + dx/2, domain_len/2 - dx/2, nx, dtype=torch.float64, device=device)
    y = torch.linspace(-domain_len/2 + dx/2, domain_len/2 - dx/2, nx, dtype=torch.float64, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    pos = torch.stack([X.flatten(), Y.flatten()], dim=1)
    N = pos.shape[0]

    # Initial concentration
    C = C0 * torch.exp(-(X**2 + Y**2) / (2 * sigma0**2)).flatten()

    # Physical parameters
    vol = dx * dx
    rho = torch.full((N,), 1.0, dtype=torch.float64, device=device)
    k = torch.full((N,), D, dtype=torch.float64, device=device)

    # Precompute geometry
    fv = pair_geometry_2d(pos, torch.full((N,), vol, dtype=torch.float64, device=device), h, eta_factor)

    # 2D calibration factor (required for consistency, see heat_conduction_2d docstring)
    factor = lattice_diffusion_factor_2d(h_factor=1.3, dx=dx, eta_factor=eta_factor, mode="k0")
    alpha_corr = D / factor

    # Time stepping (diffusion CFL: dt <= dx^2 / (4D))
    dt = 0.5 * dx**2 / D
    steps = max(1, int(math.ceil(T / dt)))
    dt = T / steps  # exact T

    for step in range(steps):
        dCdt = conduction_rhs_2d(C, k, torch.full((N,), vol, dtype=torch.float64, device=device), rho, pos, h, eta_factor, fv)
        C = C + dt * alpha_corr * dCdt

    # Metrics
    peak = C.max().item()
    r2 = (X**2 + Y**2).flatten()
    total_mass = C.sum().item()
    variance = (C * r2).sum().item() / total_mass

    # References
    ref_peak = C0 / (4 * math.pi * D * T)
    ref_var = 2 * sigma0**2 + 4 * D * T

    return {
        "dx": dx, "nx": nx, "steps": steps, "dt": dt,
        "peak": peak, "variance": variance,
        "ref_peak": ref_peak, "ref_var": ref_var,
        "err_peak": abs(peak - ref_peak) / ref_peak,
        "err_var": abs(variance - ref_var) / ref_var,
        "factor": factor
    }

def main():
    parser = argparse.ArgumentParser(description="SPH-2D-GAUSSIAN-DIFFUSION benchmark")
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--D", type=float, default=1.0)
    parser.add_argument("--C0", type=float, default=1.0)
    parser.add_argument("--sigma0", type=float, default=0.1)
    parser.add_argument("--res", type=int, default=32, help="Resolution: domain_length / dx")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default="verdict.json")
    args = parser.parse_args()

    dx = 4.0 / args.res
    res = run_case(args.D, args.T, args.C0, args.sigma0, dx, args.device)

    tol = 0.02
    pass_peak = res["err_peak"] <= tol
    pass_var = res["err_var"] <= tol
    verdict = "PASS" if (pass_peak and pass_var) else "FAIL"

    result = {
        "mission_id": "m35237",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "peak_C_at_t_T": res["ref_peak"],
            "variance_r2_at_t_T": res["ref_var"]
        },
        "got": {
            "peak_C_at_t_T": res["peak"],
            "variance_r2_at_t_T": res["variance"]
        },
        "rel_error": {
            "peak_C_at_t_T": res["err_peak"],
            "variance_r2_at_t_T": res["err_var"]
        },
        "tolerance": {"rel_tol": tol, "quantity": "peak_C_and_variance_r2_at_t_T"},
        "repro_cmd": f"python benchmarks/SPH-2D-GAUSSIAN-DIFFUSION/run.py --T {args.T} --D {args.D} --res {args.res}",
        "artifacts": [args.out],
        "notes": f"dx={res['dx']:.4f}, steps={res['steps']}, calibration_factor={res['factor']:.4f}. {verdict}: peak_err={res['err_peak']:.4f}, var_err={res['err_var']:.4f}"
    }

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
