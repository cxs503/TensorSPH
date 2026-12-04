#!/usr/bin/env python3
"""Debug: check the SPH curl sum and sign."""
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

cfg = TGVConfig(L=1.0, dx=0.05, h_factor=1.3, rho0=1000.0, sound_speed=20.0,
                gamma=7.0, viscosity=0.01, U0=1.0, waves=1, max_courant=0.3,
                t_end=1.0)
Gamma, nu, t0 = 1.0, 0.01, 0.25
pos, mass = make_lattice(cfg)
vel = oseen_velocity(pos, cfg, Gamma, nu, t0)
h = cfg.h()
pairs = periodic_pairs(pos, 2.0*h, cfg.L)
i, j = pairs
delta = minimum_image(pos[i]-pos[j], cfg.L)
_w, gw = pair_kernels(delta, h)
V = mass / 1000.0

# coef without normalization
dvx = vel[j,0] - vel[i,0]
dvy = vel[j,1] - vel[i,1]
coef = dvy * gw[:,0] - dvx * gw[:,1]
print("coef: min", float(coef.min()), "max", float(coef.max()), "mean", float(coef.mean()))
print("sum coef*V_i*V_j:", float((coef * V[i] * V[j]).sum()))

# check the analytic curl at a few points via finite difference
# pick particles near center
centre = torch.tensor([0.5, 0.5], dtype=pos.dtype)
r = torch.linalg.vector_norm(minimum_image(pos-centre, 1.0), dim=-1)
idx = torch.argsort(r)[:5]
for k in idx:
    print(f"  particle {k} at r={r[k]:.4f}: vel=({vel[k,0]:.4f},{vel[k,1]:.4f})")

# analytic vorticity at those points
r2 = r[idx]**2
omega_an = Gamma * torch.exp(-r2 / (4.0*nu*t0)) / (4.0*math.pi*nu*t0)
print("  analytic omega:", [float(o) for o in omega_an])

# SPH curl at those points (unnormalized)
omega_sp = torch.zeros(pos.shape[0], dtype=pos.dtype)
omega_sp = omega_sp.index_add(0, i, V[j]*coef).index_add(0, j, V[i]*coef)
print("  SPH omega (unnorm):", [float(omega_sp[k]) for k in idx])
