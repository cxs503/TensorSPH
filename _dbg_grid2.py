#!/usr/bin/env python3
"""Debug: where are the negative grid-curl values?"""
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

cfg = TGVConfig(L=1.0, dx=0.05, h_factor=1.3, rho0=1000.0, sound_speed=20.0,
                gamma=7.0, viscosity=0.01, U0=1.0, waves=1, max_courant=0.3,
                t_end=1.0)
Gamma, nu, t0 = 1.0, 0.01, 0.25
pos, mass = make_lattice(cfg)
vel = oseen_velocity(pos, cfg, Gamma, nu, t0)
h = cfg.h()
L = 1.0
V = mass / cfg.rho0

ngrid = 20
line = (torch.arange(ngrid, dtype=pos.dtype) + 0.5) * (L / ngrid)
gx, gy = torch.meshgrid(line, line, indexing="xy")
grid = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
d = grid[:, None, :] - pos[None, :, :]
d = minimum_image(d, L)
r2 = (d* d).sum(dim=-1)
r = torch.sqrt(r2)
w = cubic_spline_kernel(r, h)
vx = (w * V[None, :] * vel[:, 0][None, :]).sum(dim=1)
vy = (w * V[None, :] * vel[:, 1][None, :]).sum(dim=1)

vx2 = vx.reshape(ngrid, ngrid)
vy2 = vy.reshape(ngrid, ngrid)
dg = L / ngrid
dvy_dx = (torch.roll(vy2, -1, dims=1) - torch.roll(vy2, 1, dims=1)) / (2*dg)
dvx_dy = (torch.roll(vx2, -1, dims=0) - torch.roll(vx2, 1, dims=0)) / (2*dg)
omg = dvy_dx - dvx_dy

# print the field
print("grid curl field (row=y, col=x):")
for iy in range(ngrid):
    row = " ".join(f"{float(omg[iy,ix]):7.2f}" for ix in range(ngrid))
    print(f"  y={line[iy]:.2f}: {row}")
