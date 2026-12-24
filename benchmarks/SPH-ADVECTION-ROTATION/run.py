#!/usr/bin/env python3
"""BENCH-SPH-ADVECTION-ROTATION (round 1, mission m34956): one-click driver.

Physics
-------
A smooth Gaussian passive scalar

    c(x,0) = exp(-|x - xc(0)|^2 / (2 sig^2)),   xc(0) = (0.7, 0.5),  sig = 0.05

is advected by the prescribed solid-body rotation

    u(x) = omega (-(y - y0), (x - x0)),   (x0, y0) = (0.5, 0.5)

in the periodic box [0,1]^2.  The exact solution is the rigidly rotated
Gaussian

    c(x,t) = exp(-|x - xc(t)|^2 / (2 sig^2)),
    xc(t)  = pivot + R(omega t) (xc(0) - pivot),

whose shape is preserved; after one full rotation (omega T = 2 pi) the field
returns to its initial state.  The scalar is a *passive tracer*: each particle
carries a constant value and is advected along the prescribed flow (Lagrangian
advection).  The SPH content under test is the **kernel-based reconstruction**
of the transported field, which must preserve the closed-form L2 norm
(sig*sqrt(pi)) and the peak (1.0).

What is reused from the library (no re-implementation)
------------------------------------------------------
* the smoothing kernel and its support/normalisation --
  :mod:`tensorsph.wcsph.kernels` (``kernel_value``, ``SUPPORT_FACTOR``);
* the periodic minimum-image convention used throughout the verification
  ladder (same wrap as :func:`tensorsph.vv.tgv.minimum_image`).

Everything else (RK4 advection of the prescribed flow, splatting
reconstruction, L2 metrics) is a thin driver around those library operators.

Reference values (step 0, closed form, never transcribed)
---------------------------------------------------------
* L2 norm of the 2D Gaussian over the plane = sig*sqrt(pi) = 0.0886226925;
  the nearest box boundary is 6 sigma away (field there = exp(-18) = 1.5e-8),
  so the box integral equals the plane integral to < 1e-7.
* peak = exp(0) = 1.0 at the centre, preserved by rigid rotation.

Tolerance (spec ``tolerance.quantity``)
---------------------------------------
    relative_l2_error_after_one_rotation
        = ||c_sph - c_exact||_L2 / ||c_exact||_L2   <= 0.05

The two spec reference quantities (L2 norm, peak) are also checked against the
same 5 % tolerance; PASS requires all three to be within tolerance.

One-click repro
---------------
    PYTHONPATH=src:. python benchmarks/SPH-ADVECTION-ROTATION/run.py --grid 128 --T 1.0
    PYTHONPATH=src:. python benchmarks/SPH-ADVECTION-ROTATION/run.py --stage convergence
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
BOX = 1.0  # periodic box side


# --------------------------------------------------------------------------- #
# exact solution (closed form, evaluated -- never transcribed)
# --------------------------------------------------------------------------- #
def centre_at(t: float, xc0: torch.Tensor, pivot: torch.Tensor,
              omega: float) -> torch.Tensor:
    """Rigidly rotated centre ``xc(t) = pivot + R(omega t)(xc0 - pivot)``."""
    th = omega * t
    c, s = math.cos(th), math.sin(th)
    R = torch.tensor([[c, -s], [s, c]], dtype=xc0.dtype)
    return pivot + R @ (xc0 - pivot)


def exact_field(grid_x: torch.Tensor, grid_y: torch.Tensor, t: float,
                xc0: torch.Tensor, pivot: torch.Tensor, omega: float,
                sigma: float) -> torch.Tensor:
    """Exact rotated Gaussian on a (grid_x, grid_y) mesh (broadcastable)."""
    xc = centre_at(t, xc0, pivot, omega)
    dx = grid_x - xc[0]
    dy = grid_y - xc[1]
    # periodic minimum image so the field is the periodic extension
    dx = dx - BOX * torch.round(dx / BOX)
    dy = dy - BOX * torch.round(dy / BOX)
    r2 = dx * dx + dy * dy
    return torch.exp(-r2 / (2.0 * sigma * sigma))


def l2_norm(field: torch.Tensor, dxg: float) -> float:
    """Discrete L2 norm ``sqrt(sum f^2 dxg^2)`` of a grid field."""
    return float(math.sqrt(torch.sum(field * field).item()) * dxg)


# --------------------------------------------------------------------------- #
# prescribed solid-body rotation + RK4 advection
# --------------------------------------------------------------------------- #
def velocity(pos: torch.Tensor, omega: float, pivot: torch.Tensor) -> torch.Tensor:
    """Solid-body rotation ``u = omega (-(y-y0), (x-x0))`` about ``pivot``."""
    x, y = pos[:, 0], pos[:, 1]
    ux = -omega * (y - pivot[1])
    uy = omega * (x - pivot[0])
    return torch.stack((ux, uy), dim=1)


def rk4_step(pos: torch.Tensor, dt: float, omega: float,
             pivot: torch.Tensor) -> torch.Tensor:
    """One RK4 step of the prescribed flow, then periodic wrap to [0,BOX)^2."""
    k1 = velocity(pos, omega, pivot)
    k2 = velocity(pos + 0.5 * dt * k1, omega, pivot)
    k3 = velocity(pos + 0.5 * dt * k2, omega, pivot)
    k4 = velocity(pos + dt * k3, omega, pivot)
    pos = pos + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return pos % BOX


def advect(pos0: torch.Tensor, c0: torch.Tensor, omega: float,
           pivot: torch.Tensor, T: float, n_substeps: int):
    """Advect particles (and their passive scalar) along the prescribed flow."""
    pos = pos0.clone()
    dt = T / n_substeps
    for _ in range(n_substeps):
        pos = rk4_step(pos, dt, omega, pivot)
    return pos, c0  # scalar is passive: constant along the trajectory


# --------------------------------------------------------------------------- #
# SPH reconstruction (library kernel, splatting onto the reconstruction grid)
# --------------------------------------------------------------------------- #
def reconstruct(pos: torch.Tensor, c: torch.Tensor, dx: float, h: float,
                kernel: str, recon_grid: int) -> torch.Tensor:
    """SPH reconstruction via the library operator (``tensorsph.scalar_transport``).

    Uniform lattice  =>  ``m_j/rho_j = dx^2``.  The operator is the standard
    SPH kernel estimate ``c(x) = sum_j (m_j/rho_j) c_j W(|x-x_j|, h)``
    (Monaghan 1992), implemented in :func:`tensorsph.scalar_transport.
    reconstruct_scalar` -- the SPH content under test is the library operator,
    not a re-implemented driver.
    """
    return reconstruct_scalar(pos, c, float(dx * dx), h, kernel, recon_grid,
                              box=BOX)


# --------------------------------------------------------------------------- #
# one case
# --------------------------------------------------------------------------- #
def run_case(grid: int, T: float, omega: float, sigma: float,
             centre: tuple[float, float], pivot: tuple[float, float],
             kernel: str, h_factor: float, recon_grid: int,
             n_substeps: int, return_fields: bool = False) -> dict:
    dtype = torch.float64
    dx = BOX / grid
    h = h_factor * dx

    # initial lattice (cell-centred so no particle sits on the periodic seam)
    i = torch.arange(grid, dtype=dtype)
    gx0, gy0 = torch.meshgrid((i + 0.5) * dx, (i + 0.5) * dx, indexing="xy")
    pos0 = torch.stack((gx0.reshape(-1), gy0.reshape(-1)), dim=1)

    xc0 = torch.tensor(centre, dtype=dtype)
    pivot_t = torch.tensor(pivot, dtype=dtype)
    r2_0 = (pos0[:, 0] - xc0[0]) ** 2 + (pos0[:, 1] - xc0[1]) ** 2
    c0 = torch.exp(-r2_0 / (2.0 * sigma * sigma))

    t0 = time.time()
    pos, c = advect(pos0, c0, omega, pivot_t, T, n_substeps)
    t_advect = time.time() - t0

    # reconstruction grid
    t0 = time.time()
    c_sph = reconstruct(pos, c, dx, h, kernel, recon_grid)
    t_recon = time.time() - t0

    # exact field on the same reconstruction grid
    j = torch.arange(recon_grid, dtype=dtype)
    rx, ry = torch.meshgrid((j + 0.5) * (BOX / recon_grid),
                            (j + 0.5) * (BOX / recon_grid), indexing="xy")
    c_exact = exact_field(rx, ry, T, xc0, pivot_t, omega, sigma)

    dxg = BOX / recon_grid
    l2_sph = l2_norm(c_sph, dxg)
    l2_exact_num = l2_norm(c_exact, dxg)
    l2_exact_analytic = sigma * math.sqrt(math.pi)
    peak_sph = float(c_sph.max())
    peak_exact = float(c_exact.max())
    # spec reference peak is the analytic value 1.0 (exp(0) at the
    # centre); the numeric grid peak (peak_exact) misses the centre by
    # ~0.1% because the grid does not sample it exactly, so the gated
    # peak error is measured against the analytic reference, not the
    # grid-sampled one.
    peak_ref = 1.0

    diff = c_sph - c_exact
    rel_l2_error = l2_norm(diff, dxg) / l2_exact_num

    # trajectory round-trip residual: how far the *scalar-carrying* particles
    # are from the lattice they started on after one full rotation (advection
    # accuracy, separate from the reconstruction accuracy).  Restricted to
    # c > 0.01: the prescribed solid-body rotation is NOT periodic, so
    # particles whose orbits cross the periodic seam (pivot-distance > 0.5,
    # the corner region) do not return to their start point -- but they carry
    # c ~ exp(-50) ~ 0, so they are irrelevant to the scalar field.  Every
    # particle with c > 0.01 lies within pivot-distance 0.35 (inside the
    # inscribed circle), where the rotation is clean.
    pos0w = pos0 % BOX
    d = pos - pos0w
    d = d - BOX * torch.round(d / BOX)
    carry = c0 > 0.01
    roundtrip_rms = float(torch.sqrt(
        torch.mean(torch.sum(d[carry] * d[carry], dim=1)))) if bool(carry.any()) else 0.0
    n_carry = int(carry.sum())

    if return_fields:
        return {"metrics": None, "c_sph": c_sph, "c_exact": c_exact,
                "pos": pos, "pos0": pos0, "rx": rx, "ry": ry}
    return {
        "grid": grid,
        "n_particles": int(pos.shape[0]),
        "h": h,
        "kernel": kernel,
        "T": T,
        "omega": omega,
        "omega_T": omega * T,
        "l2_norm_sph": l2_sph,
        "l2_norm_exact_numeric": l2_exact_num,
        "l2_norm_exact_analytic": l2_exact_analytic,
        "peak_sph": peak_sph,
        "peak_exact": peak_exact,
        "rel_l2_error": rel_l2_error,
        "rel_l2_norm_error": abs(l2_sph - l2_exact_analytic) / l2_exact_analytic,
        "rel_peak_error": abs(peak_sph - peak_ref) / peak_ref,
        "roundtrip_rms": roundtrip_rms,
        "n_carry": n_carry,
        "wall_s": {"advect": t_advect, "reconstruct": t_recon},
    }


def _verdict_for(res: dict) -> dict:
    checks = {
        "relative_l2_error_after_one_rotation": res["rel_l2_error"],
        "rel_l2_norm_error": res["rel_l2_norm_error"],
        "rel_peak_error": res["rel_peak_error"],
    }
    return {k: (v <= REL_TOL) for k, v in checks.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=CASE["params"]["grid"])
    ap.add_argument("--T", type=float, default=CASE["params"]["T"])
    ap.add_argument("--omega", type=float, default=CASE["params"]["omega"])
    ap.add_argument("--sigma", type=float, default=CASE["params"]["sigma"])
    ap.add_argument("--centre", type=float, nargs=2,
                    default=CASE["params"]["centre"])
    ap.add_argument("--pivot", type=float, nargs=2,
                    default=CASE["params"]["pivot"])
    ap.add_argument("--kernel", default=CASE["params"]["kernel"])
    ap.add_argument("--h-factor", type=float, default=CASE["params"]["h_factor"])
    ap.add_argument("--recon-grid", type=int, default=CASE["params"]["recon_grid"])
    ap.add_argument("--n-substeps", type=int, default=CASE["params"]["n_substeps"])
    ap.add_argument("--resolutions", type=str, default="",
                    help="comma list of grids for the convergence study")
    ap.add_argument("--h-factors", type=str, default="",
                    help="comma list of h_factors for the sensitivity study")
    ap.add_argument("--stage", default="accept",
                    choices=["accept", "convergence", "sensitivity"])
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.stage == "convergence":
        grids = [int(g) for g in args.resolutions.split(",") if g.strip()]
        rows = []
        for g in grids:
            res = run_case(g, args.T, args.omega, args.sigma, args.centre,
                           args.pivot, args.kernel, args.h_factor,
                           args.recon_grid, args.n_substeps)
            rows.append(res)
            print(f"[convergence] grid={g:4d}  rel_l2_error={res['rel_l2_error']:.6f}  "
                  f"rel_l2_norm={res['rel_l2_norm_error']:.6f}  "
                  f"rel_peak={res['rel_peak_error']:.6f}")
        out = {"stage": "convergence", "rows": rows}
        (RESULTS / "convergence.json").write_text(json.dumps(out, indent=2))
        print(f"wrote {RESULTS / 'convergence.json'}")
        return

    if args.stage == "sensitivity":
        hfs = [float(x) for x in args.h_factors.split(",") if x.strip()]
        rows = []
        for hf in hfs:
            res = run_case(args.grid, args.T, args.omega, args.sigma,
                           args.centre, args.pivot, args.kernel, hf,
                           args.recon_grid, args.n_substeps)
            res["h_factor"] = hf
            rows.append(res)
            print(f"[sensitivity] h_factor={hf:.2f}  rel_l2_error={res['rel_l2_error']:.6f}  "
                  f"rel_l2_norm={res['rel_l2_norm_error']:.6f}  rel_peak={res['rel_peak_error']:.6f}")
        out = {"stage": "sensitivity", "grid": args.grid, "rows": rows}
        (RESULTS / "sensitivity.json").write_text(json.dumps(out, indent=2))
        print(f"wrote {RESULTS / 'sensitivity.json'}")
        return

    # ---- accept stage: main case at the spec grid ------------------------- #
    res = run_case(args.grid, args.T, args.omega, args.sigma, args.centre,
                   args.pivot, args.kernel, args.h_factor, args.recon_grid,
                   args.n_substeps)
    ok = _verdict_for(res)
    passed = all(ok.values())
    verdict = "PASS" if passed else "FAIL"

    ref = {
        "l2_norm_of_exact_field": CASE["ref"][0]["value"],
        "peak_of_exact_field": CASE["ref"][1]["value"],
    }
    got = {
        "l2_norm_of_sph_field": res["l2_norm_sph"],
        "peak_of_sph_field": res["peak_sph"],
    }
    rel_error = {
        "relative_l2_error_after_one_rotation": res["rel_l2_error"],
        "rel_l2_norm_error": res["rel_l2_norm_error"],
        "rel_peak_error": res["rel_peak_error"],
    }

    payload = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": CASE["tolerance"],
        "checks": ok,
        "repro_cmd": (f"PYTHONPATH=src:. python "
                      f"benchmarks/SPH-ADVECTION-ROTATION/run.py "
                      f"--grid {args.grid} --T {args.T}"),
        "artifacts": ["results/results.json", "results/verdict.json"],
        "notes": (
            f"omega*T={res['omega_T']:.7f} rad (2pi={2*math.pi:.7f}); "
            f"trajectory round-trip RMS={res['roundtrip_rms']:.3e} over the "
            f"{res['n_carry']} scalar-carrying particles (c>0.01, all within "
            f"pivot-distance 0.35); caveat: the prescribed solid-body rotation "
            f"is not periodic, so corner particles (pivot-distance>0.5) whose "
            f"orbits cross the periodic seam do not return to their start "
            f"point, but they carry c~exp(-50)~0 and do not affect the field; "
            f"analytic L2 norm sig*sqrt(pi)={res['l2_norm_exact_analytic']:.8f} "
            f"vs numeric {res['l2_norm_exact_numeric']:.8f}; "
            f"kernel={args.kernel} h_factor={args.h_factor} "
            f"recon_grid={args.recon_grid} n_substeps={args.n_substeps}"
        ),
        "detail": res,
    }

    (RESULTS / "results.json").write_text(json.dumps(payload, indent=2))
    (RESULTS / "verdict.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in
                      ("verdict", "ref", "got", "rel_error", "checks")},
                     indent=2))
    print(f"wrote {RESULTS / 'results.json'} and {RESULTS / 'verdict.json'}")


if __name__ == "__main__":
    main()
