#!/usr/bin/env python3
"""Chunked local run of SPH-BURGERS-1D-VISCOUS at dx=0.00125 (m31014).

The full run needs ~5225 steps (~518s locally), exceeding the 120s shell
window.  We split it into chunks of <=1000 steps, saving the whole Solver
(torch.save) between chunks and resuming in a fresh process.  The Solver
object (state + PairListCache) is saved/loaded intact, so the chunked run is
bit-identical to a single continuous run.

Usage:
  python3 chunk_fine.py <chunk_index> <steps_this_chunk>
Writes .cache/fine_solver.pt after each chunk; on the final chunk (when
t >= t_end) it extracts the profile, measures the 5 reference quantities,
and writes .cache/fine_result.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent          # .../m31014/.cache
REPO = HERE.parents[0]                            # .../m31014
BENCH = REPO / "benchmarks" / "SPH-BURGERS-1D-VISCOUS"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(REPO / "src"))

import run as R  # noqa: E402
from tensorsph.wcsph.solver import WCSPHConfig, Solver  # noqa: E402

U, NU, RHO0, C0, H, L, DX, T_END, HF = (1.0, 0.01, 1000.0, 1e-6,
                                        0.05, 0.4, 0.00125, 0.05, 0.7)
SOLVER_PT = HERE / "fine_solver.pt"


def build_solver() -> Solver:
    cfg = WCSPHConfig(dim=2, dx=DX, h_factor=HF, kernel="quintic",
                      rho0=RHO0, c0=C0, gamma=7.0, alpha_av=0.0,
                      beta_av=0.0, viscosity=NU, gravity=0.0, cfl=0.25,
                      boundary="none", density_calibration=True)
    xs = torch.arange(-L / 2 + DX / 2, L / 2, DX)
    ys = torch.arange(-H / 2 + DX / 2, H / 2, DX)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(
        R.tanh_profile(pos[:, 0].numpy(), U, NU), dtype=torch.float64)
    mass = torch.full((pos.shape[0],), RHO0 * DX * DX, dtype=torch.float64)
    return Solver(cfg, pos, vel, mass,
                  periodic_box=(-L / 2, L / 2, -H / 2, H / 2))


def main() -> None:
    chunk = int(sys.argv[1])
    n_steps = int(sys.argv[2])
    if chunk == 0:
        s = build_solver()
    else:
        s = torch.load(SOLVER_PT, weights_only=False)
    t0 = s.state.time
    for _ in range(n_steps):
        s.step()
        if s.state.time >= T_END:
            break
    torch.save(s, SOLVER_PT)
    print(f"[chunk {chunk}] t {t0:.5f} -> {s.state.time:.5f} "
          f"steps={s.state.steps} max_comp={s.state.max_compression:.2f}",
          flush=True)
    if s.state.time >= T_END:
        # operator check on the (near-)steady profile
        acc0 = s.force(1e-6)
        ax0 = acc0[:, 0].numpy()
        px0 = s.state.pos[:, 0].numpy()
        ref0 = NU * R.u_xx_analytic(px0, U, NU)
        op_err = (float(np.sqrt(np.mean((ax0 - ref0) ** 2)))
                  / float(np.sqrt(np.mean(ref0 ** 2))))
        x_grid = np.linspace(-L / 2 + DX, L / 2 - DX, 200)
        p = s.state.pos[:, 0].numpy()
        v = s.state.vel[:, 0].numpy()
        profile = np.zeros_like(x_grid)
        for k, xq in enumerate(x_grid):
            m = np.abs(p - xq) < DX * 0.6
            profile[k] = v[m].mean() if m.any() else np.nan
        good = ~np.isnan(profile)
        if good.any() and not good.all():
            profile[~good] = np.interp(x_grid[~good], x_grid[good],
                                        profile[good])
        got = R.measure_quantities(x_grid, profile, p, v, DX, U, NU)
        ref = {
            "u_at_shock_centre_x_0": 0.0,
            "u_at_x_0.01": float(R.tanh_profile(np.array([0.01]), U, NU)[0]),
            "u_at_x_0.02": float(R.tanh_profile(np.array([0.02]), U, NU)[0]),
            "u_at_x_0.05": float(R.tanh_profile(np.array([0.05]), U, NU)[0]),
            "shock_half_width_x_where_abs_u_0.5U":
                2.0 * NU * math.atanh(0.5) / U,
        }
        rel_error = {}
        for q in ref:
            r, g = ref[q], got[q]
            if g is None:
                rel_error[q] = None
            elif abs(r) < 1e-12:
                rel_error[q] = float(abs(g) / U)
            else:
                rel_error[q] = float(abs(g - r) / abs(r))
        mask = (x_grid >= 0.0) & (x_grid <= 0.1)
        xl, ul = x_grid[mask], profile[mask]
        uref = R.tanh_profile(xl, U, NU)
        l2 = (float(np.sqrt(np.trapezoid((ul - uref) ** 2, xl)))
              / float(np.sqrt(np.trapezoid(uref ** 2, xl))))
        out = {
            "dx": DX,
            "run": {"n_particles": int(s.state.pos.shape[0]),
                    "n_steps": int(s.state.steps),
                    "t_final": float(s.state.time),
                    "max_speed": float(s.state.max_speed),
                    "max_compression": float(s.state.max_compression),
                    "visc_operator_l2_rel_err": op_err},
            "x_grid": x_grid.tolist(),
            "profile": profile.tolist(),
            "got": got, "rel_error": rel_error,
            "l2_rel_error_0_to_0.1": l2,
        }
        (HERE / "fine_result.json").write_text(json.dumps(out, indent=2))
        print(f"[chunk {chunk}] DONE t={s.state.time:.5f} L2={l2*100:.3f}% "
              f"op_err={op_err*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
