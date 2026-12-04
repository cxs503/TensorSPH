#!/usr/bin/env python3
"""Test the SPH curl on a solid-body rotation (uniform vorticity) field."""
import math, sys
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, pair_kernels)

torch.set_num_threads(4)

def sph_curl(pos, vel, mass, cfg, pairs=None):
    """SPH curl (difference form), normalized by kernel moment."""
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
    dvy = vel[j,1] - vel[i,1]
    dvx = vel[j,0] - vel[i,0]
    coef = dvy * gw[:,0] - dvx * gw[:,1]
    out = torch.zeros(pos.shape[0], dtype=pos.dtype)
    out = out.index_add(0, i, V[j]*coef).index_add(0, j, V[i]*coef)
    return out / b

cfg = TGVConfig(L=1.0, dx=0.05, h_factor=1.3, rho0=1000.0, sound_speed=20.0,
                gamma=7.0, viscosity=0.01, U0=1.0, waves=1, max_courant=0.3,
                t_end=1.0)
pos, mass = make_lattice(cfg)
V = mass / 1000.0

# Solid body rotation: u = -omega/2 * (y-yc), v = omega/2 * (x-xc)
omega_true = 10.0
centre = torch.tensor([0.5, 0.5], dtype=pos.dtype)
delta = minimum_image(pos - centre, 1.0)
vel = torch.stack((-0.5*omega_true*delta[:,1], 0.5*omega_true*delta[:,0]), dim=-1)

omega_sp = sph_curl(pos, vel, mass, cfg)
print("SPH curl: mean", float(omega_sp.mean()), "min", float(omega_sp.min()), "max", float(omega_sp.max()))
print("total circulation:", float((omega_sp * V).sum()), "expected:", omega_true * 1.0)
print("rel err:", float(((omega_sp - omega_true)**2).mean().sqrt() / omega_true * 100))
