#!/usr/bin/env python3
"""Verify: does fixing the periodic pair search fix the operator consistency?"""
import sys, math, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "SPH-VORTEX-RING-3D"))
import torch
torch.set_default_dtype(torch.float64)
import run as R

box = 1.0
dx = 0.1
pos = R.lattice_positions_3d(box, dx)
n = pos.shape[0]
vol = torch.full((n,), box**3/n, dtype=torch.float64)
h = 1.2*dx
cutoff = 2.0*h

# --- Fixed periodic pair search (brute-force minimum-image, like 2D) ---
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

t0 = time.time()
pairs_fixed = periodic_pairs_3d_fixed(pos, cutoff, box)
pairs_buggy = R.periodic_pairs_3d(pos, cutoff, box)
print(f"pairs: fixed={pairs_fixed.shape[0]}  buggy={pairs_buggy.shape[0]}  "
      f"wall={time.time()-t0:.1f}s")

# neighbor count
i, j = pairs_fixed.unbind(dim=1)
cnt = torch.zeros(n, dtype=torch.long)
cnt = cnt.index_add(0, i, torch.ones_like(i)).index_add(0, j, torch.ones_like(j))
print(f"fixed neighbors: min={cnt.min()} max={cnt.max()} (should be constant=56)")

# --- consistency test with fixed pairs ---
K = 2.0*math.pi/box
p = torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1])
gp = R.gradient_3d(pos, p, vol, pairs_fixed, h, box)
dgp = R.divergence_3d(pos, gp, vol, pairs_fixed, h, box)
i, j, delta, gw = R.pair_geometry_3d(pos, pairs_fixed, h, box)
r2 = (delta*delta).sum(dim=1)
rdot = (delta*gw).sum(dim=1)
eta = 0.1*h
coef = -2.0*(0.5*(vol[i]+vol[j]))*rdot/(r2+eta*eta)
Lp = torch.zeros(n, dtype=torch.float64)
val = coef*(p[i]-p[j])
Lp = Lp.index_add(0, i, val).index_add(0, j, -val)
resid = (dgp + Lp)
rel = float(resid.pow(2).mean().sqrt() / Lp.pow(2).mean().sqrt())
print(f"consistency (fixed pairs): rel={rel:.4f}  (was 10.26 with buggy pairs)")

# --- projection test with fixed pairs ---
u = torch.stack([
    torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1]),
    -torch.cos(K*pos[:,0])*torch.sin(K*pos[:,1]),
    0.3*torch.sin(K*pos[:,2]),
], dim=-1)
u = u.clone()
u[:,0] = u[:,0]*(1.0 + 0.2*torch.sin(3.0*K*pos[:,1]))
before = float(R.divergence_3d(pos, u, vol, pairs_fixed, h, box).pow(2).mean().sqrt())
u_star = u
div_u = R.divergence_3d(pos, u_star, vol, pairs_fixed, h, box)
source = -(1000.0/1e-3)*div_u
p_sol = R.poisson_3d(pos, source, vol, pairs_fixed, h, box)
grad_p = R.gradient_3d(pos, p_sol, vol, pairs_fixed, h, box)
u_p = u_star - (1e-3/1000.0)*grad_p
after = float(R.divergence_3d(pos, u_p, vol, pairs_fixed, h, box).pow(2).mean().sqrt())
print(f"projection (fixed pairs): div before={before:.5f} after={after:.5f} "
      f"ratio={after/before:.5f}  (was 10.47 with buggy pairs)")
