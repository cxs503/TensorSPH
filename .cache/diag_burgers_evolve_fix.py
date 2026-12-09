#!/usr/bin/env python3
"""Quick evolution test: factor-2 fixed WCSPH on the steady Burgers tanh
profile.  Runs the production solver (now patched) for a short window and
measures the profile vs the exact tanh reference.
"""
import sys, math, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.wcsph.solver import WCSPHConfig, Solver

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05

def tanh_profile(x, U=U, nu=nu):
    return -U * np.tanh(U * x / (2.0 * nu))

def run(dx, t_end, c0=1e-6):
    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=rho0, c0=c0, gamma=7.0,
        alpha_av=0.0, beta_av=0.0,
        viscosity=nu, gravity=0.0, cfl=0.25,
        boundary="none", density_calibration=True,
    )
    xs = torch.arange(-L/2 + dx/2, L/2, dx)
    ys = torch.arange(-H/2 + dx/2, H/2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy()), dtype=torch.float64)
    mass = torch.full((n,), rho0 * dx * dx, dtype=torch.float64)
    solver = Solver(cfg, pos, vel, mass,
                    periodic_box=(-L/2, L/2, -H/2, H/2))

    # single-force operator check
    acc0 = solver.force(1e-6)
    ax0 = acc0[:, 0].numpy()
    px0 = pos[:, 0].numpy()
    py0 = pos[:, 1].numpy()
    ref0 = nu * (U**3/(2*nu**2) * (1/np.cosh(U*px0/(2*nu))**2) * np.tanh(U*px0/(2*nu)))
    row = np.abs(py0) < 0.5 * dx
    op_err = np.sqrt(np.mean((ax0[row]-ref0[row])**2)) / np.sqrt(np.mean(ref0[row]**2))

    t0 = time.time()
    n_steps = 0
    for _ in range(20000):
        solver.step()
        n_steps += 1
        if solver.state.time >= t_end:
            break
    wall = time.time() - t0

    x_grid = np.linspace(-L/2 + dx, L/2 - dx, 200)
    p = solver.state.pos[:, 0].numpy()
    v = solver.state.vel[:, 0].numpy()
    profile = np.zeros_like(x_grid)
    for k, xq in enumerate(x_grid):
        m = np.abs(p - xq) < dx * 0.6
        profile[k] = v[m].mean() if m.any() else np.nan
    good = ~np.isnan(profile)
    if good.any() and not good.all():
        profile[~good] = np.interp(x_grid[~good], x_grid[good], profile[good])

    mask = (x_grid >= 0) & (x_grid <= 0.1)
    xl, ul = x_grid[mask], profile[mask]
    ref = tanh_profile(xl)
    l2 = np.sqrt(np.trapezoid((ul-ref)**2, xl)) / np.sqrt(np.trapezoid(ref**2, xl))
    print(f"dx={dx}: n={n}, steps={n_steps}, t={solver.state.time:.4f}, "
          f"wall={wall:.1f}s, op_err={op_err:.4f}, "
          f"max_comp={solver.state.max_compression:.2f}, L2[0,0.1]={l2:.4f}")
    for xq in [0.0, 0.01, 0.02, 0.05]:
        m = np.abs(p - xq) < 0.6*dx
        got = v[m].mean() if m.any() else np.nan
        print(f"  x={xq}: got={got:.6f} ref={tanh_profile(np.array([xq]))[0]:.6f}")
    return {"l2": l2, "op_err": op_err, "max_comp": solver.state.max_compression}

if __name__ == "__main__":
    for dx in [0.005, 0.0025]:
        run(dx, t_end=0.1)
