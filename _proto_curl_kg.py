#!/usr/bin/env python3
"""Test kernel-gradient curl on the advected field (t=0.5)."""
import math, sys, time
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, tgv_rhs, pair_kernels)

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

def curl_kg(pos, vel, mass, cfg, pairs=None):
    """Kernel-gradient curl: omega_i = sum_j V_j [v_j gx - u_j gy]."""
    h = cfg.h()
    if pairs is None:
        pairs = periodic_pairs(pos, 2.0*h, cfg.L)
    i, j = pairs
    if i.numel() == 0:
        return torch.zeros(pos.shape[0], dtype=pos.dtype)
    delta = minimum_image(pos[i]-pos[j], cfg.L)
    _w, gw = pair_kernels(delta, h)
    V = mass / cfg.rho0
    coef = vel[j,1] * gw[:,0] - vel[j,0] * gw[:,1]
    out = torch.zeros(pos.shape[0], dtype=pos.dtype)
    out = out.index_add(0, i, V[j]*coef).index_add(0, j, V[i]*coef)
    return out

def run(dx, t_end=1.0, sample_times=(0.5, 1.0)):
    cfg = TGVConfig(L=1.0, dx=dx, h_factor=1.3, rho0=1000.0,
                    sound_speed=20.0, gamma=7.0, viscosity=0.01,
                    U0=1.0, waves=1, max_courant=0.3, t_end=t_end,
                    sample_every=10, rebuild_every=20, skin_factor=0.4)
    Gamma, nu, t0 = 1.0, 0.01, 0.25
    pos, mass = make_lattice(cfg)
    vel = oseen_velocity(pos, cfg, Gamma, nu, t0)
    dt = cfg.dt()
    steps = int(math.ceil(t_end / dt))
    dt = t_end / steps
    h = cfg.h()
    cutoff = 2.0*h + cfg.skin_factor*h
    pairs = periodic_pairs(pos, cutoff, cfg.L)
    t = 0.0
    samples = {}
    t0_start = time.time()
    for step in range(steps+1):
        if step % cfg.rebuild_every == 0:
            pairs = periodic_pairs(pos, cutoff, cfg.L)
        for st in sample_times:
            if st not in samples and t >= st - 0.5*dt:
                samples[st] = (pos.clone(), vel.clone(), t)
        if step == steps:
            break
        rho, _p, acc = tgv_rhs(pos, vel, mass, cfg, pairs=pairs)
        vel = vel + dt * acc
        pos = torch.remainder(pos + dt * vel, cfg.L)
        t += dt
    for st in sample_times:
        if st not in samples:
            samples[st] = (pos.clone(), vel.clone(), t)
    print(f"--- dx={dx} particles={pos.shape[0]} steps={steps} dt={dt:.2e} wall={time.time()-t0_start:.1f}s ---")
    V = mass / cfg.rho0
    for st, (p, v, tt) in samples.items():
        omega = curl_kg(p, v, mass, cfg)
        G_tot = float((omega * V).sum())
        # analytic vorticity at the same positions (using the Oseen t0)
        omega_an = oseen_vorticity_analytic(p, cfg, Gamma, nu, t0)
        G_an = float((omega_an * V).sum())
        # peak vorticity
        print(f"  t={st:.2f}: G_tot={G_tot:.4f} (analytic {G_an:.4f}) "
              f"omega_peak={float(omega.max()):.2f} (an {float(omega_an.max()):.2f})")

if __name__ == "__main__":
    run(0.05)
    run(0.025)
