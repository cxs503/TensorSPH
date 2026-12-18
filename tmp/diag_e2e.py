#!/usr/bin/env python3
"""End-to-end: fixed pair search + adjoint operators on the vortex ring."""
import sys, math, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "SPH-VORTEX-RING-3D"))
import torch
torch.set_default_dtype(torch.float64)
import run as R

box = 1.0
Rr, r0, Gamma, nu, rho0 = 0.1, 0.01, 1.0, 0.01, 1000.0

def periodic_pairs_3d_fixed(pos, cutoff, box, chunk=1024):
    n = pos.shape[0]
    index = torch.arange(n, device=pos.device)
    rows_i, rows_j = [], []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = pos[start:stop, None, :] - pos[None, :, :]
        block = block - box * torch.round(block / box)
        r2 = block.square().sum(dim=-1)
        ii = index[start:stop, None].expand(stop - start, n)
        jj = index[None, :].expand(stop - start, n)
        mask = (r2 < cutoff * cutoff) & (jj > ii)
        if not bool(mask.any()):
            continue
        rows_i.append(ii[mask])
        rows_j.append(jj[mask])
    if not rows_i:
        empty = torch.zeros(0, dtype=torch.long, device=pos.device)
        return torch.stack((empty, empty), dim=1)
    return torch.stack((torch.cat(rows_i), torch.cat(rows_j)), dim=1)

def _pg(pos, pairs, h, box):
    i, j = pairs.unbind(dim=1)
    delta = pos[i] - pos[j]
    delta = delta - box * torch.round(delta / box)
    gw = R.cubic_spline_gradient_3d(delta, h)
    return i, j, gw

def D(pos, u, vol, pairs, h, box):
    n = pos.shape[0]
    i, j, gw = _pg(pos, pairs, h, box)
    du = ((u[j] - u[i]) * gw).sum(dim=1)
    out = torch.zeros(n, dtype=u.dtype, device=u.device)
    out = out.index_add(0, i, vol[j] * du)
    out = out.index_add(0, j, vol[i] * du)
    return out

def G(pos, p, vol, pairs, h, box):
    n = pos.shape[0]
    i, j, gw = _pg(pos, pairs, h, box)
    coef = vol[j] * p[i] + vol[i] * p[j]
    contrib = coef[:, None] * gw
    out = torch.zeros((n, 3), dtype=p.dtype, device=p.device)
    out = out.index_add(0, i, contrib)
    out = out.index_add(0, j, -contrib)
    return out

def viscous_lap(pos, u, vol, pairs, h, box, nu):
    """nu * laplacian(u) using the graph Laplacian (single sum, cheap)."""
    if nu <= 0.0:
        return torch.zeros_like(u)
    i, j, delta, gw = R.pair_geometry_3d(pos, pairs, h, box)
    r2 = (delta*delta).sum(dim=1)
    rdot = (delta*gw).sum(dim=1)
    eta = 0.1*h
    coef = -2.0*(0.5*(vol[i]+vol[j]))*rdot/(r2+eta*eta)
    acc = []
    for d in range(3):
        val = coef*(u[i,d]-u[j,d])
        out = torch.zeros(pos.shape[0], dtype=u.dtype, device=u.device)
        out = out.index_add(0, i, val).index_add(0, j, -val)
        acc.append(-nu*out)
    return torch.stack(acc, dim=-1)

def project_adjoint(pos, u_star, vol, pairs, h, box, rho, dt,
                    rel_tol=1e-10, max_iter=5000):
    n = pos.shape[0]
    div_star = D(pos, u_star, vol, pairs, h, box)
    # CG on A p = rhs, A = -D G (positive), zero-mean gauge
    def apply_A(q):
        q = q - q.mean()
        a = -D(pos, G(pos, q, vol, pairs, h, box), vol, pairs, h, box)
        return a - a.mean()
    i, j, gw = _pg(pos, pairs, h, box)
    w = (gw*gw).sum(dim=1)
    diag = torch.zeros(n, dtype=pos.dtype)
    diag = diag.index_add(0, i, (vol[i]+vol[j])*w)
    diag = diag.index_add(0, j, (vol[i]+vol[j])*w)
    diag = diag.clamp_min(1e-30)
    inv = 1.0/diag
    rhs = -(rho/dt)*div_star
    rhs = rhs - rhs.mean()
    p = torch.zeros(n, dtype=pos.dtype)
    r = rhs.clone()
    z = inv*r
    d = z.clone()
    rz = (r*z).sum()
    norm0 = torch.linalg.vector_norm(rhs).clamp_min(1e-300)
    it = 0
    for it in range(1, max_iter+1):
        ad = apply_A(d)
        denom = (d*ad).sum()
        if float(denom.abs()) <= 0.0:
            break
        alpha = rz/denom
        p = p + alpha*d
        r = r - alpha*ad
        if float(torch.linalg.vector_norm(r)/norm0) < rel_tol:
            break
        z = inv*r
        rz_new = (r*z).sum()
        if float(rz.abs()) <= 0.0:
            break
        d = z + (rz_new/rz)*d
        rz = rz_new
    p = p - p.mean()
    u = u_star - (dt/rho)*G(pos, p, vol, pairs, h, box)
    div_new = D(pos, u, vol, pairs, h, box)
    scale = torch.linalg.vector_norm(div_star).clamp_min(1e-300)
    return u, p, {"cg_iter": it,
                  "div_ratio": float(torch.linalg.vector_norm(div_new)/scale)}

def short_run(dx, n_steps, courant=0.05, h_factor=1.2, shifting=0.3, label=""):
    t0 = time.time()
    pos = R.lattice_positions_3d(box, dx)
    n = pos.shape[0]
    vol = torch.full((n,), box**3/n, dtype=torch.float64)
    vel = R.vortex_ring_velocity_3d(pos, box, Rr, r0, Gamma)
    h = h_factor*dx
    u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
    dt = min(courant*h/u0max, h*h/(16.0*nu))
    t = 0.0
    umax_hist = [u0max]
    div_hist = [float(D(pos, vel, vol, periodic_pairs_3d_fixed(pos, 2.0*h, box), h, box).pow(2).mean().sqrt())]
    for step in range(n_steps):
        pairs = periodic_pairs_3d_fixed(pos, 2.0*h, box)
        u_star = vel + dt*viscous_lap(pos, vel, vol, pairs, h, box, nu)
        vel, _p, info = project_adjoint(pos, u_star, vol, pairs, h, box, rho0, dt)
        if shifting > 0:
            pos = R.shift_positions_3d(pos, vol, pairs, h, box,
                                       amplitude=shifting, dx=dx, speed=vel, dt=dt)
        t += dt
        umax_hist.append(float(torch.linalg.vector_norm(vel, dim=-1).max()))
        div_hist.append(float(D(pos, vel, vol, pairs, h, box).pow(2).mean().sqrt()))
    print(f"{label:20s} dx={dx:.3f} N={n:5d} steps={n_steps} dt={dt:.2e} "
          f"u_max: {umax_hist[0]:.3f} -> {umax_hist[-1]:.3f} (peak {max(umax_hist):.3f}) "
          f"div_rms: {div_hist[0]:.3f} -> {div_hist[-1]:.3e} "
          f"wall={time.time()-t0:.1f}s", flush=True)
    return umax_hist, div_hist

print("=== fixed pairs + adjoint operators ===", flush=True)
short_run(0.1, 30, label="adjoint_dx0.1")
