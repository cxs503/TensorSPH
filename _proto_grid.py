#!/usr/bin/env python3
"""Test grid-based metrics for the Oseen vortex."""
import math, sys, time
sys.path.insert(0, "src")
import torch
from tensorsph.vv.tgv import (TGVConfig, make_lattice, periodic_pairs,
                              minimum_image, tgv_rhs, cubic_spline_kernel)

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

def interp_grid(pos, vel, mass, cfg, ngrid):
    """Interpolate SPH velocity onto a regular grid (periodic)."""
    h = cfg.h()
    L = cfg.L
    V = mass / cfg.rho0
    # grid points (cell centers)
    line = (torch.arange(ngrid, dtype=pos.dtype) + 0.5) * (L / ngrid)
    gx, gy = torch.meshgrid(line, line, indexing="xy")
    grid = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    # for each grid point, find particles within 2h (minimum image)
    # vectorized: grid[:,None,:] - pos[None,:,:]
    d = grid[:, None, :] - pos[None, :, :]
    d = minimum_image(d, L)
    r2 = (d*d).sum(dim=-1)
    r = torch.sqrt(r2)
    w = cubic_spline_kernel(r, h)  # (ngrid^2, npart)
    # v_grid = sum_i V_i v_i W
    vx = (w * V[None, :] * vel[:, 0][None, :]).sum(dim=1)
    vy = (w * V[None, :] * vel[:, 1][None, :]).sum(dim=1)
    return grid, torch.stack((vx, vy), dim=-1)

def grid_curl(grid, vgrid, ngrid, L):
    """Finite-difference curl on the grid."""
    # reshape
    vx = vgrid[:, 0].reshape(ngrid, ngrid)
    vy = vgrid[:, 1].reshape(ngrid, ngrid)
    dg = L / ngrid
    # omega = dvy/dx - dvx/dy (central differences)
    dvy_dx = (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1)) / (2*dg)
    dvx_dy = (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0)) / (2*dg)
    return dvy_dx - dvx_dy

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
    ngrid = int(round(1.0 / dx))
    for st, (p, v, tt) in samples.items():
        grid, vg = interp_grid(p, v, mass, cfg, ngrid)
        mag = torch.linalg.vector_norm(vg, dim=-1)
        umax = float(mag.max())
        # peak radius
        centre = torch.tensor([0.5, 0.5], dtype=grid.dtype)
        dg = minimum_image(grid - centre, 1.0)
        rg = torch.linalg.vector_norm(dg, dim=-1)
        # find grid point with max |u|
        imax = int(torch.argmax(mag))
        rc_est = float(rg[imax])
        # circulation from grid curl
        omg = grid_curl(grid, vg, ngrid, 1.0)
        dA = (1.0/ngrid)**2
        Gamma_tot = float((omg * dA).sum())
        # reference
        tt_ref = st + t0
        u_ref = 0.6382 * Gamma / (4*math.pi*math.sqrt(nu*tt_ref))
        rc_ref = 2.2418 * math.sqrt(nu*tt_ref)
        print(f"  t={st:.2f}: u_max={umax:.4f} (ref {u_ref:.4f}, err {(umax-u_ref)/u_ref*100:.1f}%) "
              f"rc={rc_est:.4f} (ref {rc_ref:.4f}) Gamma_tot={Gamma_tot:.4f}")

if __name__ == "__main__":
    run(0.05)
    run(0.025)
