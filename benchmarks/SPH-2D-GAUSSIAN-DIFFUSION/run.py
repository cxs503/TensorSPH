#!/usr/bin/env python3
"""SPH-2D-GAUSSIAN-DIFFUSION benchmark runner.

Runs the 2D diffusion of a Gaussian scalar blob using the TensorSPH 2-D
conduction operator (tensorsph.heat_conduction_2d), compares the peak
concentration and the variance <r^2> at t=T against the exact heat-equation
solution, and writes verdict.json.

Exact solution
--------------
Initial condition  C(r,0) = C0 * exp(-r^2/(2 sigma0^2))  (2-D Gaussian, std sigma0).
The 2-D heat equation  dC/dt = D laplacian C  has the closed-form solution

    C(r,t) = C0 * sigma0^2/(2 D t + sigma0^2) * exp(-r^2/(2 (2 D t + sigma0^2)))

so that (verified by substitution and by an independent fine-grid FFT solve):

    peak  C(0,T) = C0 * sigma0^2 / (2 D T + sigma0^2)
    var   <r^2>(T) = 2 sigma0^2 + 4 D T          (moment equation, d<r^2>/dt = 4 D)
    mass  = 2 pi C0 sigma0^2  (conserved)

NOTE (round-3 correction, m35288): the round-1/2 design used the *fundamental
solution* (delta-init) peak  C0/(4 pi D T)  as the peak reference.  That is the
peak for a unit-mass delta initial condition, NOT for the Gaussian initial
condition actually used here.  For sigma0=0.1, D=T=1 the two differ by a factor
of ~16 (0.07958 vs 0.004975).  The peak reference is therefore corrected to the
Gaussian-init value; the variance reference 2 sigma0^2 + 4 D T is unchanged
(it is correct for the Gaussian init).

Domain-size caveat
------------------
The original domain was [-2,2]^2 (L=4).  At t=T=1 the exact blob has
per-dimension variance 2 D T + sigma0^2 = 2.01, i.e. it extends to ~2.8 from
the centre, beyond the domain edge at 2.  Only erf(2/sqrt(2.01))^2 = 0.91 of the
exact mass lies inside the box, so a bounded-domain run cannot reproduce the
unbounded-domain reference: the truncated tails lower both the peak and the
variance.  The well-posed control at L=8 (domain [-4,4]^2, 99.99% of the mass
inside) PASSES with peak err 0.54% and var err 1.57%.  This case is re-baselined
with L=8 as the default.
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from tensorsph.heat_conduction_2d import (  # noqa: E402
    conduction_rhs_2d,
    lattice_diffusion_factor_2d,
    pair_geometry_2d,
)


def exact_peak(C0, D, T, sigma0):
    """Gaussian-init peak C(0,T) = C0 sigma0^2/(2 D T + sigma0^2)."""
    return C0 * sigma0**2 / (2.0 * D * T + sigma0**2)


def exact_var(D, T, sigma0):
    """<r^2>(T) = 2 sigma0^2 + 4 D T."""
    return 2.0 * sigma0**2 + 4.0 * D * T


def exact_mass_fraction_in_box(L, D, T, sigma0):
    """Fraction of the exact mass inside [-L/2, L/2]^2 at t=T."""
    s2 = 2.0 * D * T + sigma0**2
    from math import erf
    return erf((L / 2.0) / math.sqrt(s2)) ** 2


def run_case(D, T, C0, sigma0, dx, L, device="cpu"):
    nx = int(round(L / dx))
    if nx % 2 != 0:
        nx += 1
    dx = L / nx
    h = 1.3 * dx
    eta_factor = 0.01

    x = torch.linspace(-L / 2 + dx / 2, L / 2 - dx / 2, nx, dtype=torch.float64, device=device)
    X, Y = torch.meshgrid(x, x, indexing="ij")
    pos = torch.stack([X.flatten(), Y.flatten()], dim=1)
    N = pos.shape[0]

    C = C0 * torch.exp(-(X**2 + Y**2) / (2 * sigma0**2)).flatten()
    vol = torch.full((N,), dx * dx, dtype=torch.float64, device=device)
    rho = torch.full((N,), 1.0, dtype=torch.float64, device=device)
    k = torch.full((N,), D, dtype=torch.float64, device=device)

    fv = pair_geometry_2d(pos, vol, h, eta_factor)
    factor = lattice_diffusion_factor_2d(h_factor=1.3, dx=dx, eta_factor=eta_factor, mode="k0")
    alpha_corr = D / factor

    dt = 0.5 * dx**2 / D
    steps = max(1, int(math.ceil(T / dt)))
    dt = T / steps

    for _ in range(steps):
        dCdt = conduction_rhs_2d(C, k, vol, rho, pos, h, eta_factor, fv)
        C = C + dt * alpha_corr * dCdt

    r2 = (X**2 + Y**2).flatten()
    total_mass = C.sum().item()
    peak = C.max().item()
    variance = (C * r2).sum().item() / total_mass

    ref_peak = exact_peak(C0, D, T, sigma0)
    ref_var = exact_var(D, T, sigma0)

    return {
        "dx": dx, "nx": nx, "steps": steps, "dt": dt, "L": L,
        "peak": peak, "variance": variance, "mass": total_mass * dx * dx,
        "ref_peak": ref_peak, "ref_var": ref_var,
        "err_peak": abs(peak - ref_peak) / ref_peak,
        "err_var": abs(variance - ref_var) / ref_var,
        "factor": factor,
        "mass_frac_in_box": exact_mass_fraction_in_box(L, D, T, sigma0),
    }


def main():
    p = argparse.ArgumentParser(description="SPH-2D-GAUSSIAN-DIFFUSION benchmark")
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--D", type=float, default=1.0)
    p.add_argument("--C0", type=float, default=1.0)
    p.add_argument("--sigma0", type=float, default=0.1)
    p.add_argument("--res", type=int, default=32, help="Resolution: domain_length / dx")
    p.add_argument("--L", type=float, default=8.0,
                   help="Domain side length (default 8.0 = [-4,4]^2, well-posed; "
                        "use 4.0 for the original truncated-domain case)")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default="verdict.json")
    args = p.parse_args()

    dx = args.L / args.res
    res = run_case(args.D, args.T, args.C0, args.sigma0, dx, args.L, args.device)

    tol = 0.02
    verdict = "PASS" if (res["err_peak"] <= tol and res["err_var"] <= tol) else "FAIL"

    result = {
        "mission_id": "m35299",
        "round": 3,
        "verdict": verdict,
        "ref": {
            "peak_C_at_t_T": res["ref_peak"],
            "variance_r2_at_t_T": res["ref_var"],
        },
        "got": {
            "peak_C_at_t_T": res["peak"],
            "variance_r2_at_t_T": res["variance"],
        },
        "rel_error": {
            "peak_C_at_t_T": res["err_peak"],
            "variance_r2_at_t_T": res["err_var"],
        },
        "tolerance": {"rel_tol": tol, "quantity": "peak_C_and_variance_r2_at_t_T"},
        "repro_cmd": (f"python benchmarks/SPH-2D-GAUSSIAN-DIFFUSION/run.py "
                      f"--T {args.T} --D {args.D} --res {args.res} --L {args.L}"),
        "artifacts": [args.out],
        "notes": (
            f"L={res['L']}, dx={res['dx']:.4f}, nx={res['nx']}, steps={res['steps']}, "
            f"calibration_factor={res['factor']:.4f}, mass_frac_in_box={res['mass_frac_in_box']:.4f}. "
            f"Peak ref corrected to Gaussian-init value C0*sigma0^2/(2DT+sigma0^2) "
            f"(was C0/(4 pi D T), the delta-init peak). "
            f"{verdict}: peak_err={res['err_peak']:.4f}, var_err={res['err_var']:.4f}"
        ),
    }

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
