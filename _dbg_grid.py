#!/usr/bin/env python3
"""Debug grid-based curl on the initial Oseen field."""
import math, sys
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, cubic_spline_kernel)

torch.set_num_threads(4)

def oseen_velocity(pos, cfg, Gamma, nu, t0):
    L = cfg.L
    centre = torch.tensor([0.5*L, 0.5*L], dtype=pos.dtype, device=pos.device)
    delta = minimum_image(pos - centre, L)
    r2 = (delta*delta).sum(dim=-1)
    r = torch.sqrt(r2)
    fac = 1.0 - torch.exp(-r2 / (4.0*nu*t0))
    ut = torch.where(r > 1e-12, Gamma * fac / (2.0*math.pi*r), torch.zeros_like(r))
    safe = r.clamp_min(1e-12)
    ex = -delta[:,1] / safe
    ey =  delta[:,0] / safe
    return torch.stack((ut*ex, ut*ey), dim=-1)

def oseen_vorticity_analytic(pos, cfg, Gamma, nu, t0):
    L = cfg.L
    centre = torch.tensor([0.5*L, 0.5*L], dtype=pos.dtype, device=pos.device)
    delta = minimum_image(pos - centre, L)
    r2 = (delta*delta).sum(dim=-1)
    return Gamma * torch.exp(-r2 / (4.0*nu*t0)) / (4.0*math.pi*nu*t0)

cfg = TGVConfig(L=1.0, dx=0.05, h_factor=1.3, rho0=1000.0, sound_speed=20.0,
                gamma=7.0, viscosity=0.01, U0=1.0, waves=1, max_courant=0.3,
                t_end=1.0)
Gamma, nu, t0 = 1.0, 0.01, 0.25
pos, mass = make_lattice(cfg)
vel = oseen_velocity(pos, cfg, Gamma, nu, t0)
h = cfg.h()
L = 1.0
V = mass / cfg.rho0

# Interpolate onto grid
ngrid = 20
line = (torch.arange(ngrid, dtype=pos.dtype) + 0.5) * (L / ngrid)
gx, gy = torch.meshgrid(line, line, indexing="xy")
grid = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
d = grid[:, None, :] - pos[None, :, :]
d = minimum_image(d, L)
r2 = (d*d).sum(dim=-1)
r = torch.sqrt(r2)
w = cubic_spline_kernel(r, h)
vx = (w * V[None, :] * vel[:, 0][None, :]).sum(dim=1)
vy = (w * V[None, :] * vel[:, 1][None, :]).sum(dim=1)
vgrid = torch.stack((vx, vy), dim=-1)

# Check interpolation: sum of weights
wsum = (w * V[None, :]).sum(dim=1)
print("weight sum: min", float(wsum.min()), "max", float(wsum.max()), "mean", float(wsum.mean()))

# Grid curl
vx2 = vx.reshape(ngrid, ngrid)
vy2 = vy.reshape(ngrid, ngrid)
dg = L / ngrid
dvy_dx = (torch.roll(vy2, -1, dims=1) - torch.roll(vy2, 1, dims=1)) / (2*dg)
dvx_dy = (torch.roll(vx2, -1, dims=0) - torch.roll(vx2, 1, dims=0)) / (2*dg)
omg = dvy_dx - dvx_dy
print("grid curl: min", float(omg.min()), "max", float(omg.max()), "mean", float(omg.mean()))
print("total circulation:", float((omg * dg*dg).sum()))

# Analytic vorticity on grid
omega_an = oseen_vorticity_analytic(grid, cfg, Gamma, nu, t0).reshape(ngrid, ngrid)
print("analytic omega: min", float(omega_an.min()), "max", float(omega_an.max()), "mean", float(omega_an.mean()))
print("analytic total:", float((omega_an * dg*dg).sum()))

# Compare at center
ic = ngrid//2
print(f"center: grid curl={float(omg[ic,ic]):.2f} analytic={float(omega_an[ic,ic]):.2f}")
print(f"near center: grid curl={float(omg[ic,ic+1]):.2f} analytic={float(omega_an[ic,ic+1]):.2f}")
