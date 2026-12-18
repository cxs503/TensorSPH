#!/usr/bin/env python3
"""Time a single step of the fixed+adjoint solver."""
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

t0 = time.time()
pairs = periodic_pairs_3d_fixed(pos, 2.0*h, box)
print(f"pairs: {pairs.shape[0]}  wall={time.time()-t0:.2f}s")

t0 = time.time()
div = D(pos, vel, vol, pairs, h, box)
print(f"D: wall={time.time()-t0:.2f}s  div_rms={float(div.pow(2).mean().sqrt()):.4f}")

t0 = time.time()
gp = G(pos, div, vol, pairs, h, box)
print(f"G: wall={time.time()-t0:.2f}s")

t0 = time.time()
dgp = D(pos, gp, vol, pairs, h, box)
print(f"D(G): wall={time.time()-t0:.2f}s  (one A application)")

# time a single CG iteration
t0 = time.time()
q = torch.randn(n, dtype=torch.float64)
q = q - q.mean()
a = -D(pos, G(pos, q, vol, pairs, h, box), vol, pairs, h, box)
a = a - a.mean()
print(f"A application: wall={time.time()-t0:.2f}s")
