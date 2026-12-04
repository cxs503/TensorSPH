#!/usr/bin/env python3
"""Debug the vorticity computation for the Oseen vortex."""
import math, sys
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, pair_kernels)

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

def vorticity(pos, vel, mass, cfg, pairs=None):
    h = cfg.h()
    if pairs is None:
        pairs = periodic_pairs(pos, 2.0*h, cfg.L)
    i, j = pairs
    if i.numel() == 0:
        return torch.zeros(pos.shape[0], dtype=pos.dtype)
    delta = minimum_image(pos[i]-pos[j], cfg.L)
    _w, gw = pair_kernels(delta, h)
    rdot = (delta*gw).sum(dim=1)
    V = mass / 1000.0
    b = torch.zeros(pos.shape[0], dtype=pos.dtype)
    b = b.index_add(0, i, -(rdot*V[j])).index_add(0, j, -(rdot*V[i]))
    b = (b / 2.0).clamp_min(1e-30)
    dvx = vel[j,0] - vel[i,0]
    dvy = vel[j,1] - vel[i,1]
    coef = dvy * gw[:,0] - dvx * gw[:,1]
    out = torch.zeros(pos.shape[0], dtype=pos.dtype)
    out = out.index_add(0, i, V[j]*coef).index_add(0, j, V[i]*coef)
    return out / b

cfg = TGVConfig(L=1.0, dx=0.05, h_factor=1.3, rho0=1000.0, sound_speed=20.0,
                gamma=7.0, viscosity=0.01, U0=1.0, waves=1, max_courant=0.3,
                t_end=1.0)
Gamma, nu, t0 = 1.0, 0.01, 0.25
pos, mass = make_lattice(cfg)
vel = oseen_velocity(pos, cfg, Gamma, nu, t0)
omega_an = oseen_vorticity_analytic(pos, cfg, Gamma, nu, t0)
omega_sp = vorticity(pos, vel, mass, cfg)

print("analytic vorticity: peak", float(omega_an.max()), "sum*V", float((omega_an * mass/1000).sum()))
print("SPH vorticity:      peak", float(omega_sp.max()), "sum*V", float((omega_sp * mass/1000).sum()))
print("rel err (L2):", float(((omega_sp-omega_an)**2).sum().sqrt() / (omega_an**2).sum().sqrt() * 100))

# check b normalization
h = cfg.h()
pairs = periodic_pairs(pos, 2.0*h, cfg.L)
i, j = pairs
delta = minimum_image(pos[i]-pos[j], cfg.L)
_w, gw = pair_kernels(delta, h)
rdot = (delta*gw).sum(dim=1)
V = mass / 1000.0
b = torch.zeros(pos.shape[0], dtype=pos.dtype)
b = b.index_add(0, i, -(rdot*V[j])).index_add(0, j, -(rdot*V[i]))
print("b/2 range:", float((b/2).min()), float((b/2).max()), "mean", float((b/2).mean()))
