#!/usr/bin/env python3
"""Test: un-renormalized adjoint-consistent operators + fixed pair search."""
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

pairs = periodic_pairs_3d_fixed(pos, cutoff, box)

# --- un-renormalized adjoint-consistent operators ---
def _pg(pos, pairs, h, box):
    i, j = pairs.unbind(dim=1)
    delta = pos[i] - pos[j]
    delta = delta - box * torch.round(delta / box)
    gw = R.cubic_spline_gradient_3d(delta, h)
    return i, j, gw

def D(pos, u, vol, pairs, h, box):
    i, j, gw = _pg(pos, pairs, h, box)
    du = ((u[j] - u[i]) * gw).sum(dim=1)
    out = torch.zeros(n, dtype=u.dtype, device=u.device)
    out = out.index_add(0, i, vol[j] * du)
    out = out.index_add(0, j, vol[i] * du)
    return out

def G(pos, p, vol, pairs, h, box):
    i, j, gw = _pg(pos, pairs, h, box)
    coef = vol[j] * p[i] + vol[i] * p[j]
    contrib = coef[:, None] * gw
    out = torch.zeros((n, 3), dtype=p.dtype, device=p.device)
    out = out.index_add(0, i, contrib)
    out = out.index_add(0, j, -contrib)
    return out

# T1: first-order consistency of D on a solenoidal field
K = 2.0*math.pi/box
u_sol = torch.stack([
    torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1]),
    -torch.cos(K*pos[:,0])*torch.sin(K*pos[:,1]),
    torch.zeros_like(pos[:,0]),
], dim=-1)
div_sol = D(pos, u_sol, vol, pairs, h, box)
print(f"[T1] D of solenoidal field: rms={float(div_sol.pow(2).mean().sqrt()):.3e} (should be ~0)")

# T2: G vs analytic gradient
p = torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1])
gp = G(pos, p, vol, pairs, h, box)
gp_exact = torch.stack([
    K*torch.cos(K*pos[:,0])*torch.cos(K*pos[:,1]),
    -K*torch.sin(K*pos[:,0])*torch.sin(K*pos[:,1]),
    torch.zeros_like(pos[:,0]),
], dim=-1)
rel = float((gp - gp_exact).norm() / gp_exact.norm())
print(f"[T2] G vs analytic grad: rel_err={rel:.4f} (should be small)")

# T3: consistency D(G p) + L_graph p
dgp = D(pos, G(pos, p, vol, pairs, h, box), vol, pairs, h, box)
i, j, delta, gw = R.pair_geometry_3d(pos, pairs, h, box)
r2 = (delta*delta).sum(dim=1)
rdot = (delta*gw).sum(dim=1)
eta = 0.1*h
coef = -2.0*(0.5*(vol[i]+vol[j]))*rdot/(r2+eta*eta)
Lp = torch.zeros(n, dtype=torch.float64)
val = coef*(p[i]-p[j])
Lp = Lp.index_add(0, i, val).index_add(0, j, -val)
resid = (dgp + Lp)
rel3 = float(resid.pow(2).mean().sqrt() / Lp.pow(2).mean().sqrt())
print(f"[T3] D(G p) + L_graph p: rel={rel3:.4f} (graph L vs adjoint composition)")

# T4: projection with adjoint operators (A = -D G)
u = u_sol.clone()
u[:,0] = u[:,0]*(1.0 + 0.2*torch.sin(3.0*K*pos[:,1]))
before = float(D(pos, u, vol, pairs, h, box).pow(2).mean().sqrt())
# CG on A p = rhs, A = -D G (positive)
def apply_A(q):
    return -D(pos, G(pos, q, vol, pairs, h, box), vol, pairs, h, box)
i, j, gw = _pg(pos, pairs, h, box)
w = (gw*gw).sum(dim=1)
diag = torch.zeros(n, dtype=torch.float64)
diag = diag.index_add(0, i, (vol[i]+vol[j])*w)
diag = diag.index_add(0, j, (vol[i]+vol[j])*w)
diag = diag.clamp_min(1e-30)
inv = 1.0/diag
rhs = -(1000.0/1e-3)*D(pos, u, vol, pairs, h, box)
rhs = rhs - rhs.mean()
p_sol = torch.zeros(n, dtype=torch.float64)
r = rhs.clone()
z = inv*r
d = z.clone()
rz = (r*z).sum()
norm0 = torch.linalg.vector_norm(rhs).clamp_min(1e-300)
for it in range(1, 5001):
    ad = apply_A(d) - apply_A(d).mean()
    denom = (d*ad).sum()
    if float(denom.abs()) <= 0.0:
        break
    alpha = rz/denom
    p_sol = p_sol + alpha*d
    r = r - alpha*ad
    if float(torch.linalg.vector_norm(r)/norm0) < 1e-10:
        break
    z = inv*r
    rz_new = (r*z).sum()
    if float(rz.abs()) <= 0.0:
        break
    d = z + (rz_new/rz)*d
    rz = rz_new
p_sol = p_sol - p_sol.mean()
u_p = u - (1e-3/1000.0)*G(pos, p_sol, vol, pairs, h, box)
after = float(D(pos, u_p, vol, pairs, h, box).pow(2).mean().sqrt())
print(f"[T4] adjoint projection: div before={before:.5f} after={after:.5f} "
      f"ratio={after/before:.2e}  cg_iter={it}  (should be << 1)")
