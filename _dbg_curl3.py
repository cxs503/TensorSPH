#!/usr/bin/env python3
"""Test the kernel-gradient form of the SPH curl."""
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

cfg = TGVConfig(L=1.0, dx=0.05, h_factor=1.3, rho0=1000.0, sound_speed=20.0,
                gamma=7.0, viscosity=0.01, U0=1.0, waves=1, max_courant=0.3,
                t_end=1.0)
Gamma, nu, t0 = 1.0, 0.01, 0.25
pos, mass = make_lattice(cfg)
vel = oseen_velocity(pos, cfg, Gamma, nu, t0)
h = cfg.h()
V = mass / 1000.0
pairs = periodic_pairs(pos, 2.0*h, cfg.L)
i, j = pairs
delta = minimum_image(pos[i]-pos[j], cfg.L)
_w, gw = pair_kernels(delta, h)

# kernel-gradient form: omega_i = sum_j V_j [v_j gx - u_j gy]
omega_kg = torch.zeros(pos.shape[0], dtype=pos.dtype)
coef_kg = vel[j,1] * gw[:,0] - vel[j,0] * gw[:,1]
omega_kg = omega_kg.index_add(0, i, V[j]*coef_kg).index_add(0, j, V[i]*coef_kg)

# difference form: omega_i = sum_j V_j [(v_j-v_i) gx - (u_j-u_i) gy]
omega_df = torch.zeros(pos.shape[0], dtype=pos.dtype)
coef_df = (vel[j,1]-vel[i,1]) * gw[:,0] - (vel[j,0]-vel[i,0]) * gw[:,1]
omega_df = omega_df.index_add(0, i, V[j]*coef_df).index_add(0, j, V[i]*coef_df)

omega_an = oseen_vorticity_analytic(pos, cfg, Gamma, nu, t0)
print("kernel-gradient: peak", float(omega_kg.max()), "total", float((omega_kg*V).sum()))
print("difference:      peak", float(omega_df.max()), "total", float((omega_df*V).sum()))
print("analytic:        peak", float(omega_an.max()), "total", float((omega_an*V).sum()))
print("KG rel err:", float(((omega_kg-omega_an)**2).sum().sqrt() / (omega_an**2).sum().sqrt() * 100))
print("DF rel err:", float(((omega_df-omega_an)**2).sum().sqrt() / (omega_an**2).sum().sqrt() * 100))
