#!/usr/bin/env python3
"""Check droplet_impact rhs: does the viscous acceleration match nu*u_xx
for the initial tanh profile (before any motion)?"""
import sys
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

def u_xx_analytic(x, U=U, nu=nu):
    th = U * x / (2.0 * nu)
    sech2 = 1.0 / np.cosh(th) ** 2
    return U**3 / (2.0 * nu**2) * sech2 * np.tanh(th)

for dx in [0.005, 0.0025]:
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
    rho, p, acc = rhs(pos, vel, mass, cfg, wrap_width=L)
    ax = acc[:, 0].numpy()
    px = pos[:, 0].numpy()
    py = pos[:, 1].numpy()
    ref = nu * u_xx_analytic(px)
    row = np.abs(py) < 0.5 * dx
    err = np.sqrt(np.mean((ax[row] - ref[row])**2)) / np.sqrt(np.mean(ref[row]**2))
    print(f"dx={dx}: n={n}, L2_rel_err(visc vs nu*u_xx)={err:.4f}")
    for xq in [0.0, 0.01, 0.02]:
        m = np.abs(px - xq) < 0.6*dx
        if m.any():
            print(f"   x={xq}: got_ax={ax[m].max():.4f} "
                  f"ref_nu_uxx={nu*u_xx_analytic(xq):.4f}")
