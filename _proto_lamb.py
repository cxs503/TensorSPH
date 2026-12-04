#!/usr/bin/env python3
"""Quick prototype: run the Oseen vortex with the WCSPH solver from vv/tgv."""
import math, sys, time
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, tgv_rhs, kinetic_energy,
                              cubic_spline_kernel, pair_kernels)

torch.set_num_threads(4)

def oseen_velocity(pos, cfg, Gamma, nu, t0):
    """Oseen vortex velocity field at time t=0 (t0 = r0^2/(4 nu))."""
    L = cfg.L
    centre = torch.tensor([0.5*L, 0.5*L], dtype=pos.dtype, device=pos.device)
    delta = minimum_image(pos - centre, L)
    r2 = (delta*delta).sum(dim=-1)
    r = torch.sqrt(r2)
    # u_theta = Gamma/(2 pi r) [1 - exp(-r^2/(4 nu t0))]
    # at r=0: u_theta -> 0
    fac = 1.0 - torch.exp(-r2 / (4.0*nu*t0))
    ut = torch.where(r > 1e-12, Gamma * fac / (2.0*math.pi*r), torch.zeros_like(r))
    # e_theta = (-y/r, x/r)
    safe = r.clamp_min(1e-12)
    ex = -delta[:,1] / safe
    ey =  delta[:,0] / safe
    return torch.stack((ut*ex, ut*ey), dim=-1)

def vorticity(pos, vel, mass, cfg, pairs=None):
    """SPH curl: omega_i = (1/b_i) sum_j V_j [(v_j-v_i) gx - (u_j-u_i) gy]."""
    h = cfg.h()
    if pairs is None:
        pairs = periodic_pairs(pos, 2.0*h, cfg.L)
    i, j = pairs
    if i.numel() == 0:
        return torch.zeros(pos.shape[0], dtype=pos.dtype)
    delta = minimum_image(pos[i]-pos[j], cfg.L)
    _w, gw = pair_kernels(delta, h)
    rho = None
    # b_i = sum_j -V_j r_ij . grad W_ij / dim
    rdot = (delta*gw).sum(dim=1)
    V = mass / 1000.0  # rho0
    b = torch.zeros(pos.shape[0], dtype=pos.dtype)
    b = b.index_add(0, i, -(rdot*V[j])).index_add(0, j, -(rdot*V[i]))
    b = (b / 2.0).clamp_min(1e-30)
    dvx = vel[j,0] - vel[i,0]
    dvy = vel[j,1] - vel[i,1]
    coef = dvy * gw[:,0] - dvx * gw[:,1]
    out = torch.zeros(pos.shape[0], dtype=pos.dtype)
    out = out.index_add(0, i, V[j]*coef).index_add(0, j, V[i]*coef)
    return out / b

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
        # sample at requested times
        for st in sample_times:
            if st not in samples and t >= st - 0.5*dt:
                samples[st] = (pos.clone(), vel.clone(), t)
        if step == steps:
            break
        rho, _p, acc = tgv_rhs(pos, vel, mass, cfg, pairs=pairs)
        vel = vel + dt * acc
        pos = torch.remainder(pos + dt * vel, cfg.L)
        t += dt
    # ensure final sample
    for st in sample_times:
        if st not in samples:
            samples[st] = (pos.clone(), vel.clone(), t)
    print(f"--- dx={dx} particles={pos.shape[0]} steps={steps} dt={dt:.2e} wall={time.time()-t0_start:.1f}s ---")
    for st, (p, v, tt) in samples.items():
        umax = float(torch.linalg.vector_norm(v, dim=-1).max())
        # radial profile
        centre = torch.tensor([0.5, 0.5], dtype=p.dtype)
        delta = minimum_image(p - centre, 1.0)
        r = torch.linalg.vector_norm(delta, dim=-1)
        mag = torch.linalg.vector_norm(v, dim=-1)
        # find peak radius via binning
        nbins = 40
        rmax = 0.5
        edges = torch.linspace(0, rmax, nbins+1)
        rc_est = None
        best = -1
        for k in range(nbins):
            lo, hi = edges[k], edges[k+1]
            m = (r >= lo) & (r < hi)
            if m.sum() > 0:
                avg = float(mag[m].mean())
                if avg > best:
                    best = avg
                    rc_est = 0.5*(lo+hi)
        # circulation from vorticity
        omega = vorticity(p, v, mass, cfg)
        V = mass / 1000.0
        Gamma_tot = float((omega * V).sum())
        # reference
        tt_ref = st + t0
        u_ref = 0.6382 * Gamma / (4*math.pi*math.sqrt(nu*tt_ref))
        rc_ref = 2.2418 * math.sqrt(nu*tt_ref)
        print(f"  t={st:.2f}: u_max={umax:.4f} (ref {u_ref:.4f}, err {(umax-u_ref)/u_ref*100:.1f}%) "
              f"rc={rc_est:.4f} (ref {rc_ref:.4f}) Gamma_tot={Gamma_tot:.4f}")

if __name__ == "__main__":
    run(0.05)
    run(0.025)
