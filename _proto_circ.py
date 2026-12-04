#!/usr/bin/env python3
"""Test circulation profile from particle velocities."""
import math, sys, time
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, tgv_rhs)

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

def circulation_profile(pos, vel, cfg, Gamma, nu, t0, t, Rmax=0.5, nbins=50):
    """Gamma(R) = 2 pi R * <u_t>(R) from particle velocities."""
    L = cfg.L
    centre = torch.tensor([0.5*L, 0.5*L], dtype=pos.dtype, device=pos.device)
    delta = minimum_image(pos - centre, L)
    r = torch.linalg.vector_norm(delta, dim=-1)
    safe = r.clamp_min(1e-12)
    # tangential component: u_t = u * e_theta = -u * y/r + v * x/r
    ut = -vel[:,0] * delta[:,1] / safe + vel[:,1] * delta[:,0] / safe
    edges = torch.linspace(0, Rmax, nbins+1)
    prof = []
    for k in range(nbins):
        lo, hi = edges[k], edges[k+1]
        m = (r >= lo) & (r < hi)
        if m.sum() > 0:
            R = 0.5*(lo+hi)
            ut_avg = float(ut[m].mean())
            G = 2*math.pi*R*ut_avg
            prof.append((R, ut_avg, G, int(m.sum())))
    return prof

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
    for st, (p, v, tt) in samples.items():
        umax = float(torch.linalg.vector_norm(v, dim=-1).max())
        tt_ref = st + t0
        u_ref = 0.6382 * Gamma / (4*math.pi*math.sqrt(nu*tt_ref))
        rc_ref = 2.2418 * math.sqrt(nu*tt_ref)
        print(f"  t={st:.2f}: u_max={umax:.4f} (ref {u_ref:.4f}, err {(umax-u_ref)/u_ref*100:.1f}%)")
        prof = circulation_profile(p, v, cfg, Gamma, nu, t0, st)
        # print key radii
        for R, ut_avg, G, n in prof:
            if abs(R - 0.2) < 0.01 or abs(R - 0.5) < 0.01:
                G_ref = Gamma * (1 - math.exp(-R*R/(4*nu*tt_ref)))
                print(f"    R={R:.3f}: <u_t>={ut_avg:.4f} Gamma={G:.4f} (ref {G_ref:.4f}) n={n}")

if __name__ == "__main__":
    run(0.05)
    run(0.025)
