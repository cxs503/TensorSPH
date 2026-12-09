#!/usr/bin/env python3
"""Diagnostic: can the droplet_impact rhs (calibrated viscosity, factor 2.0,
periodic-x via wrap_width) solve the 1D viscous Burgers equation?

Setup: 1D-in-2D thin channel, periodic x, no walls, pressureless (c0=1e-6),
initial = exact steady tanh profile.  If the operator is right, the profile
should stay on the tanh solution (Du/Dt ~ 0).
"""
import sys, math, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.droplet_impact import Config, rhs

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05

def tanh_profile(x, U=U, nu=nu):
    return -U * np.tanh(U * x / (2.0 * nu))

def run(dx, t_end, c0=1e-6):
    cfg = Config(
        dx=dx, h_factor=1.3, rho0=rho0, sound_speed=c0, gamma=7.0,
        gravity=0.0, viscosity=nu, dt=1e-4, steps=0, output_every=1000,
        pool_width=L, pool_depth=H, boundary="none", wall_layers=0,
        wall_friction=0.0, fail_fast=False, device="cpu",
    )
    xs = torch.arange(-L/2 + dx/2, L/2, dx)
    ys = torch.arange(-H/2 + dx/2, H/2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy()), dtype=torch.float64)
    mass = torch.full((n,), rho0 * dx * dx, dtype=torch.float64)

    h = cfg.h_factor * dx
    dt = min(0.3 * h / max(c0, 1e-6), 0.125 * h * h / nu)
    steps = int(round(t_end / dt))
    print(f"dx={dx}: n={n}, dt={dt:.2e}, steps={steps}", flush=True)

    t0 = time.time()
    for step in range(steps):
        _, _, acc = rhs(pos, vel, mass, cfg, wrap_width=L)
        vel = vel + dt * acc
        pos = pos + dt * vel
        pos[:, 0] = torch.remainder(pos[:, 0] + L/2, L) - L/2
        if step % max(1, steps//10) == 0:
            ux = vel[:, 0]
            print(f"  t={step*dt:.4f}: max|u|={ux.abs().max():.4f} "
                  f"mean|u|={ux.abs().mean():.4f}", flush=True)
    wall = time.time() - t0

    # measure profile on a fine grid
    x_grid = np.linspace(-L/2 + dx, L/2 - dx, 200)
    p = pos[:, 0].numpy(); v = vel[:, 0].numpy()
    profile = np.array([
        v[np.abs(p-xq) < 0.6*dx].mean() if (np.abs(p-xq) < 0.6*dx).any() else np.nan
        for xq in x_grid])
    good = ~np.isnan(profile)
    if good.any() and not good.all():
        profile[~good] = np.interp(x_grid[~good], x_grid[good], profile[good])
    # L2 rel error over [0, 0.1]
    mask = (x_grid >= 0) & (x_grid <= 0.1)
    xl, ul = x_grid[mask], profile[mask]
    ref = tanh_profile(xl)
    l2 = np.sqrt(np.trapezoid((ul-ref)**2, xl)) / np.sqrt(np.trapezoid(ref**2, xl))
    print(f"  wall={wall:.1f}s, L2_rel_err[0,0.1]={l2:.4f}")
    for xq in [0.0, 0.01, 0.02, 0.05]:
        m = np.abs(p - xq) < 0.6*dx
        got = v[m].mean() if m.any() else np.nan
        print(f"  x={xq}: got={got:.6f} ref={tanh_profile(np.array([xq]))[0]:.6f}")
    return {"l2": l2, "profile": profile, "x_grid": x_grid}

if __name__ == "__main__":
    for dx in [0.005, 0.0025]:
        run(dx, t_end=0.05)
