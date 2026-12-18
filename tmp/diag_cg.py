#!/usr/bin/env python3
"""Test CG convergence with different preconditioners for A = D D^T."""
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
u_star = vel + dt*R.viscous_laplacian_3d(pos, vel, vol, pairs, h, box, nu)
div_star = D(pos, u_star, vol, pairs, h, box)
rhs = -(rho0/dt)*div_star
rhs = rhs - rhs.mean()

def apply_A(q):
    q = q - q.mean()
    a = -D(pos, G(pos, q, vol, pairs, h, box), vol, pairs, h, box)
    return a - a.mean()

# Preconditioner 1: Jacobi from pair coefficients
i, j, gw = _pg(pos, pairs, h, box)
w = (gw*gw).sum(dim=1)
diag1 = torch.zeros(n, dtype=pos.dtype)
diag1 = diag1.index_add(0, i, (vol[i]+vol[j])*w)
diag1 = diag1.index_add(0, j, (vol[i]+vol[j])*w)
diag1 = diag1.clamp_min(1e-30)

# Preconditioner 2: graph Laplacian diagonal
i2, j2, delta2, gw2 = R.pair_geometry_3d(pos, pairs, h, box)
r2 = (delta2*delta2).sum(dim=1)
rdot = (delta2*gw2).sum(dim=1)
eta = 0.1*h
coef2 = -2.0*(0.5*(vol[i2]+vol[j2]))*rdot/(r2+eta*eta)
diag2 = torch.zeros(n, dtype=pos.dtype)
diag2 = diag2.index_add(0, i2, coef2).index_add(0, j2, coef2)
diag2 = diag2.clamp_min(1e-30)

for name, diag in [("jacobi_pair", diag1), ("graph_lap_diag", diag2)]:
    inv = 1.0/diag
    p = torch.zeros(n, dtype=pos.dtype)
    r = rhs.clone()
    z = inv*r
    d = z.clone()
    rz = (r*z).sum()
    norm0 = torch.linalg.vector_norm(rhs).clamp_min(1e-300)
    t0 = time.time()
    it = 0
    for it in range(1, 5001):
        ad = apply_A(d)
        denom = (d*ad).sum()
        if float(denom.abs()) <= 0.0:
            break
        alpha = rz/denom
        p = p + alpha*d
        r = r - alpha*ad
        if float(torch.linalg.vector_norm(r)/norm0) < 1e-10:
            break
        z = inv*r
        rz_new = (r*z).sum()
        if float(rz.abs()) <= 0.0:
            break
        d = z + (rz_new/rz)*d
        rz = rz_new
    print(f"{name}: cg_iter={it}  wall={time.time()-t0:.1f}s  "
          f"final_resid={float(torch.linalg.vector_norm(r)/norm0):.2e}")
