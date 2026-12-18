#!/usr/bin/env python3
"""Hybrid: graph-Laplacian Poisson solve + adjoint gradient correction.
Measure the residual divergence after projection."""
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
dx = 0.1
h = 1.2*dx

pos = R.lattice_positions_3d(box, dx)
n = pos.shape[0]
vol = torch.full((n,), box**3/n, dtype=torch.float64)
vel = R.vortex_ring_velocity_3d(pos, box, Rr, r0, Gamma)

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

pairs = periodic_pairs_3d_fixed(pos, 2.0*h, box)
u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
dt = min(0.05*h/u0max, h*h/(16.0*nu))

# Hybrid projection: graph-Laplacian Poisson + adjoint gradient correction
def project_hybrid(pos, u_star, vol, pairs, h, box, rho, dt,
                   rel_tol=1e-10, max_iter=5000):
    div_star = D(pos, u_star, vol, pairs, h, box)
    # graph-Laplacian Poisson solve (cheap, single sum)
    p = R.poisson_3d(pos, -(rho/dt)*div_star, vol, pairs, h, box,
                     rel_tol=rel_tol, max_iter=max_iter)
    # adjoint gradient correction
    u = u_star - (dt/rho)*G(pos, p, vol, pairs, h, box)
    div_new = D(pos, u, vol, pairs, h, box)
    scale = torch.linalg.vector_norm(div_star).clamp_min(1e-300)
    return u, p, float(torch.linalg.vector_norm(div_new)/scale)

# Test on the vortex IC
u_star = vel + dt*R.viscous_laplacian_3d(pos, vel, vol, pairs, h, box, nu)
t0 = time.time()
u, p, ratio = project_hybrid(pos, u_star, vol, pairs, h, box, rho0, dt)
print(f"hybrid (graph Poisson + adjoint G): div_ratio={ratio:.2e}  "
      f"wall={time.time()-t0:.2f}s")

# Compare: original (graph Poisson + renormalized G)
u2, p2 = R.project_3d(pos, u_star, vol, pairs, h, box, rho0, dt)
div2 = R.divergence_3d(pos, u2, vol, pairs, h, box)
scale = torch.linalg.vector_norm(R.divergence_3d(pos, u_star, vol, pairs, h, box)).clamp_min(1e-300)
print(f"original (graph Poisson + renorm G): div_ratio={float(torch.linalg.vector_norm(div2)/scale):.2e}")

# Compare: adjoint (A=D D^T + adjoint G) - the true projection
def project_adjoint(pos, u_star, vol, pairs, h, box, rho, dt,
                    rel_tol=1e-10, max_iter=5000):
    n = pos.shape[0]
    div_star = D(pos, u_star, vol, pairs, h, box)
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
    return u, p, float(torch.linalg.vector_norm(div_new)/scale), it

t0 = time.time()
u3, p3, ratio3, it3 = project_adjoint(pos, u_star, vol, pairs, h, box, rho0, dt)
print(f"adjoint (A=D D^T + adjoint G): div_ratio={ratio3:.2e}  cg={it3}  "
      f"wall={time.time()-t0:.2f}s")
