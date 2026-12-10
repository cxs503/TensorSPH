#!/usr/bin/env python3
"""Quick: L2 error at t=0.1, 0.2 for droplet_impact Burgers (dx=0.005)."""
import sys, time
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

def l2_err(profile, x_grid):
    mask = (x_grid >= 0) & (x_grid <= 0.1)
    xl, ul = x_grid[mask], profile[mask]
    ref = tanh_profile(xl)
    return np.sqrt(np.trapezoid((ul-ref)**2, xl)) / np.sqrt(np.trapezoid(ref**2, xl))

def measure(pos, vel, x_grid, dx):
    p = pos[:, 0].numpy(); v = vel[:, 0].numpy()
    profile = np.array([
        (v[np.abs(p-xq) < 0.6*dx].mean() if (np.abs(p-xq) < 0.6*dx).any() else np.nan)
        for xq in x_grid])
    good = ~np.isnan(profile)
    if good.any() and not good.all():
        profile[~good] = np.interp(x_grid[~good], x_grid[good], profile[good])
    return profile

dx = 0.005
cfg = Config(
    dx=dx, h_factor=1.3, rho0=rho0, sound_speed=1e-6, gamma=7.0,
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
dt = min(0.3 * h / 1e-6, 0.125 * h * h / nu)
x_grid = np.linspace(-L/2 + dx, L/2 - dx, 200)
t0 = time.time()
for step in range(int(round(0.2 / dt))):
    _, _, acc = rhs(pos, vel, mass, cfg, wrap_width=L)
    vel = vel + dt * acc
    pos = pos + dt * vel
    pos[:, 0] = torch.remainder(pos[:, 0] + L/2, L) - L/2
    t = step * dt
    if abs(t - 0.05) < dt/2 or abs(t - 0.1) < dt/2 or abs(t - 0.15) < dt/2 or abs(t - 0.2) < dt/2:
        prof = measure(pos, vel, x_grid, dx)
        print(f"  t={t:.3f}: L2={l2_err(prof, x_grid):.4f} "
              f"mean|u|={np.abs(vel[:,0].numpy()).mean():.4f}", flush=True)
print(f"wall={time.time()-t0:.1f}s")
