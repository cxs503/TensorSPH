#!/usr/bin/env python3
"""BENCH-SPH-2D-SCALAR-ADVECTION (round 1, mission m35240): one-click driver.

Physics
-------
A smooth Gaussian passive scalar

    c(x,0) = C0 exp(-|x - xc(0)|^2 / (2 sig^2)),   xc(0) = (0, 0)

is advected by a uniform flow

    u(x) = (U, 0)

in the periodic 2D box [-L, L]^2 (mapped to [0, 2L)^2 for the solver).
The exact solution is the rigidly translated Gaussian

    c(x,t) = C0 exp(-|x - xc(t)|^2 / (2 sig^2)),
    xc(t)  = xc(0) + (U t, 0),

whose shape is preserved and whose peak translates at speed U.
The SPH content under test is the **kernel-based reconstruction**
of the transported field, which must preserve the peak position to
within the specified tolerance.

What is reused from the library (no re-implementation)
------------------------------------------------------
* the smoothing kernel and its support/normalisation --
  :mod:`tensorsph.wcsph.kernels` (``kernel_value``, ``SUPPORT_FACTOR``);
* the periodic minimum-image convention used throughout the verification
  ladder (same wrap as :func:`tensorsph.vv.tgv.minimum_image`).
* the scalar reconstruction operator --
  :func:`tensorsph.scalar_transport.reconstruct_scalar`.

Everything else (uniform-flow advection, splatting reconstruction,
peak-finding metrics) is a thin driver around those library operators.

Reference values (step 0, closed form, never transcribed)
---------------------------------------------------------
* peak_x_position_at_t_T = U * T = 1.0 * 1.0 = 1.0.
  The exact peak is at xc(T) = (1.0, 0.0) in the [-2, 2]^2 box.
* peak_C_at_t_T = C0 / (4 pi kappa T) = 1.0 / (4 * pi * 0.01 * 1.0) = 7.957747...
  (This is the fundamental solution of the advection-diffusion equation.
   SPH has no physical diffusion; the SPH peak value will be reduced by
   reconstruction error. The tolerance is only applied to peak_x_position.)

Tolerance (spec ``tolerance.quantity``)
---------------------------------------
    relative error in peak_x_position_at_t_T
        = |x_peak_sph - U*T| / |U*T|   <= 0.02

One-click repro
---------------
    PYTHONPATH=src:. python benchmarks/SPH-2D-SCALAR-ADVECTION/run.py --T 1.0 --res 64
    PYTHONPATH=src:. python benchmarks/SPH-2D-SCALAR-ADVECTION/run.py --resolutions 32,64,128
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from tensorsph.wcsph import kernels  # noqa: E402
from tensorsph.scalar_transport import reconstruct_scalar  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CASE = json.loads((HERE / "case.json").read_text())
MISSION_ID = CASE["mission_id"]
ROUND = CASE["round"]
REL_TOL = float(CASE["tolerance"]["rel_tol"])
BOX = 4.0  # domain is [-2, 2] x [-2, 2], so side length is 4.0


# --------------------------------------------------------------------------- #
# exact solution (closed form, evaluated -- never transcribed)
# --------------------------------------------------------------------------- #
def exact_field(grid_x: torch.Tensor, grid_y: torch.Tensor, t: float,
                xc0: torch.Tensor, U: float, C0: float, sigma: float) -> torch.Tensor:
    """Exact translated Gaussian on a (grid_x, grid_y) mesh (broadcastable)."""
    xc = xc0 + torch.tensor([U * t, 0.0], dtype=xc0.dtype)
    dx = grid_x - xc[0]
    dy = grid_y - xc[1]
    # periodic minimum image so the field is the periodic extension
    dx = dx - BOX * torch.round(dx / BOX)
    dy = dy - BOX * torch.round(dy / BOX)
    r2 = dx * dx + dy * dy
    return C0 * torch.exp(-r2 / (2.0 * sigma * sigma))


def find_peak(field: torch.Tensor, recon_grid: int, box: float) -> tuple:
    """Find the peak location and value of a grid field."""
    peak_idx = torch.argmax(field)
    peak_row = peak_idx // recon_grid
    peak_col = peak_idx % recon_grid
    peak_x = (peak_col + 0.5) * (box / recon_grid)
    peak_y = (peak_row + 0.5) * (box / recon_grid)
    peak_val = float(field.flatten()[peak_idx])
    return peak_x, peak_y, peak_val


# --------------------------------------------------------------------------- #
# uniform flow advection
# --------------------------------------------------------------------------- #
def advect_uniform(pos0: torch.Tensor, U: float, T: float, box: float) -> torch.Tensor:
    """Uniform flow advection: x(t) = x0 + (U t, 0), wrapped to [0, box)."""
    pos = pos0 + torch.tensor([U * T, 0.0], dtype=pos0.dtype)
    return pos % box


# --------------------------------------------------------------------------- #
# SPH reconstruction (library kernel, splatting onto the reconstruction grid)
# --------------------------------------------------------------------------- #
def reconstruct(pos: torch.Tensor, c: torch.Tensor, dx: float, h: float,
                kernel: str, recon_grid: int, box: float) -> torch.Tensor:
    """SPH reconstruction via the library operator (``tensorsph.scalar_transport``)."""
    return reconstruct_scalar(pos, c, float(dx * dx), h, kernel, recon_grid, box=box)


# --------------------------------------------------------------------------- #
# one case
# --------------------------------------------------------------------------- #
def run_case(res: int, T: float, U: float, C0: float, sigma: float,
             kernel: str, h_factor: float, recon_grid: int,
             n_substeps: int, return_fields: bool = False) -> dict:
    dtype = torch.float64
    dx = BOX / res
    h = h_factor * dx

    # initial lattice (cell-centred so no particle sits on the periodic seam)
    i = torch.arange(res, dtype=dtype)
    gx0, gy0 = torch.meshgrid((i + 0.5) * dx, (i + 0.5) * dx, indexing="xy")
    pos0 = torch.stack((gx0.reshape(-1), gy0.reshape(-1)), dim=1)

    xc0 = torch.tensor([BOX / 2, BOX / 2], dtype=dtype)
    r2_0 = (pos0[:, 0] - xc0[0]) ** 2 + (pos0[:, 1] - xc0[1]) ** 2
    c0 = C0 * torch.exp(-r2_0 / (2.0 * sigma * sigma))

    t0 = time.time()
    pos = advect_uniform(pos0, U, T, BOX)
    t_advect = time.time() - t0

    # reconstruction grid
    t0 = time.time()
    c_sph = reconstruct(pos, c0, dx, h, kernel, recon_grid, BOX)
    t_recon = time.time() - t0

    # exact field on the same reconstruction grid
    j = torch.arange(recon_grid, dtype=dtype)
    rx, ry = torch.meshgrid((j + 0.5) * (BOX / recon_grid),
                            (j + 0.5) * (BOX / recon_grid), indexing="xy")
    c_exact = exact_field(rx, ry, T, xc0, U, C0, sigma)

    # Find peaks
    peak_x_sph, peak_y_sph, peak_c_sph = find_peak(c_sph, recon_grid, BOX)
    peak_x_exact, peak_y_exact, peak_c_exact = find_peak(c_exact, recon_grid, BOX)

    # Periodic distance for peak position error
    dx_peak = peak_x_sph - peak_x_exact
    dy_peak = peak_y_sph - peak_y_exact
    dx_peak = dx_peak - BOX * torch.round(torch.tensor(dx_peak / BOX)).item()
    dy_peak = dy_peak - BOX * torch.round(torch.tensor(dy_peak / BOX)).item()
    peak_pos_error = math.sqrt(dx_peak ** 2 + dy_peak ** 2)
    peak_x_error = abs(dx_peak)

    rel_peak_x_error = peak_x_error / abs(U * T)

    if return_fields:
        return {"metrics": None, "c_sph": c_sph, "c_exact": c_exact,
                "pos": pos, "pos0": pos0, "rx": rx, "ry": ry}
    return {
        "res": res,
        "n_particles": int(pos.shape[0]),
        "h": float(h),
        "kernel": kernel,
        "T": float(T),
        "U": float(U),
        "peak_x_sph": float(peak_x_sph),
        "peak_x_exact": float(peak_x_exact),
        "peak_pos_error": float(peak_pos_error),
        "peak_x_error": float(peak_x_error),
        "rel_peak_x_error": float(rel_peak_x_error),
        "peak_c_sph": float(peak_c_sph),
        "peak_c_exact": float(peak_c_exact),
        "rel_peak_c_error": float(abs(peak_c_sph - peak_c_exact) / peak_c_exact) if peak_c_exact > 0 else 0.0,
        "wall_s": {"advect": float(t_advect), "reconstruct": float(t_recon)},
    }


def _verdict_for(res: dict) -> dict:
    checks = {
        "relative_peak_x_error": res["rel_peak_x_error"],
    }
    return {k: (v <= REL_TOL) for k, v in checks.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=CASE["params"]["resolutions"][1])
    ap.add_argument("--T", type=float, default=CASE["params"]["T"])
    ap.add_argument("--U", type=float, default=CASE["params"]["U"])
    ap.add_argument("--C0", type=float, default=CASE["params"]["C0"])
    ap.add_argument("--sigma", type=float, default=CASE["params"]["sigma"])
    ap.add_argument("--kernel", default=CASE["params"]["kernel"])
    ap.add_argument("--h-factor", type=float, default=CASE["params"]["h_factor"])
    ap.add_argument("--recon-grid", type=int, default=CASE["params"]["recon_grid"])
    ap.add_argument("--n-substeps", type=int, default=CASE["params"]["n_substeps"])
    ap.add_argument("--resolutions", type=str, default="",
                    help="comma list of grids for the convergence study")
    ap.add_argument("--h-factors", type=str, default="",
                    help="comma list of h_factors for the sensitivity study")
    ap.add_argument("--stage", type=str, default="",
                    help="convergence or sensitivity study")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    results = []

    if args.stage == "convergence" or args.resolutions:
        grids = [int(g) for g in args.resolutions.split(",")] if args.resolutions else CASE["params"]["resolutions"]
        for res in grids:
            res_dict = run_case(res, args.T, args.U, args.C0, args.sigma,
                                args.kernel, args.h_factor, args.recon_grid, args.n_substeps)
            results.append(res_dict)
            print(f"res={res}: rel_peak_x_error={res_dict['rel_peak_x_error']:.6f} "
                  f"(tol={REL_TOL}) {'PASS' if res_dict['rel_peak_x_error'] <= REL_TOL else 'FAIL'}")
    else:
        res_dict = run_case(args.res, args.T, args.U, args.C0, args.sigma,
                            args.kernel, args.h_factor, args.recon_grid, args.n_substeps)
        results.append(res_dict)
        print(f"res={args.res}: rel_peak_x_error={res_dict['rel_peak_x_error']:.6f} "
              f"(tol={REL_TOL}) {'PASS' if res_dict['rel_peak_x_error'] <= REL_TOL else 'FAIL'}")

    # Save results
    with open(RESULTS / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {RESULTS / 'results.json'}")


if __name__ == "__main__":
    main()
