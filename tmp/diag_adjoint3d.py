#!/usr/bin/env python3
"""Verify: do the 3D adjoint-consistent operators fix the instability?"""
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

# ---- 3D adjoint-consistent operators (G = -D^T, A = D D^T) ----
def _pair_geom_3d(pos, pairs, h, box):
    i, j = pairs.unbind(dim=1)
    delta = pos[i] - pos[j]
    delta = delta - box * torch.round(delta / box)
    gw = R.cubic_spline_gradient_3d(delta, h)
    return i, j, gw

def pair_div_3d(pos, u, vol, pairs, h, box):
    """D u|_i = sum_j V_j (u_j - u_i) . grad_i W_ij"""
    n = pos.shape[0]
    if pairs.numel() == 0:
        return torch.zeros(n, dtype=pos.dtype, device=pos.device)
    i, j, gw = _pair_geom_3d(pos, pairs, h, box)
    du = ((u[j] - u[i]) * gw).sum(dim=1)
    out = torch.zeros(n, dtype=u.dtype, device=u.device)
    out = out.index_add(0, i, vol[j] * du)
    out = out.index_add(0, j, vol[i] * du)
    return out

def adjoint_grad_3d(pos, p, vol, pairs, h, box):
    """G p = -D^T p, the exact Euclidean adjoint of pair_div_3d."""
    n = pos.shape[0]
    if pairs.numel() == 0:
        return torch.zeros((n, 3), dtype=pos.dtype, device=pos.device)
    i, j, gw = _pair_geom_3d(pos, pairs, h, box)
    coef = vol[j] * p[i] + vol[i] * p[j]
    contrib = coef[:, None] * gw
    out = torch.zeros((n, 3), dtype=p.dtype, device=p.device)
    out = out.index_add(0, i, contrib)
    out = out.index_add(0, j, -contrib)
    return out

def adjoint_lap_3d(pos, p, vol, pairs, h, box):
    """(D G) p, symmetric negative semi-definite."""
    return pair_div_3d(pos, adjoint_grad_3d(pos, p, vol, pairs, h, box),
                       vol, pairs, h, box)

def poisson_adjoint_3d(pos, rhs, vol, pairs, h, box, gauge=0,
                       rel_tol=1e-10, max_iter=20000):
    """CG on A p = rhs with A = D D^T (positive), p[gauge]=0."""
    n = pos.shape[0]
    fixed = torch.zeros(n, dtype=torch.bool)
    fixed[gauge] = True
    def apply(q):
        return -adjoint_lap_3d(pos, q, vol, pairs, h, box)
    i, j, gw = _pair_geom_3d(pos, pairs, h, box)
    w = (gw * gw).sum(dim=1)
    diag = torch.zeros(n, dtype=pos.dtype)
    diag = diag.index_add(0, i, (vol[i] + vol[j]) * w)
    diag = diag.index_add(0, j, (vol[i] + vol[j]) * w)
    diag = diag.clamp_min(1e-30)
    inv = torch.where(fixed, torch.zeros_like(diag), 1.0 / diag)
    rhs = torch.where(fixed, torch.zeros_like(rhs), rhs)
    p = torch.zeros(n, dtype=pos.dtype)
    r = rhs.clone()
    z = inv * r
    d = z.clone()
    rz = (r * z).sum()
    norm0 = torch.linalg.vector_norm(rhs).clamp_min(1e-300)
    it = 0
    for it in range(1, max_iter + 1):
        ad = torch.where(fixed, torch.zeros_like(d), apply(d))
        denom = (d * ad).sum()
        if float(denom.abs()) <= 0.0:
            break
        alpha = rz / denom
        p = p + alpha * d
        r = r - alpha * ad
        if float(torch.linalg.vector_norm(r) / norm0) < rel_tol:
            break
        z = inv * r
        rz_new = (r * z).sum()
        if float(rz.abs()) <= 0.0:
            break
        d = z + (rz_new / rz) * d
        rz = rz_new
    return p, it

def project_adjoint_3d(pos, u_star, vol, pairs, h, box, rho, dt,
                       rel_tol=1e-10, max_iter=20000):
    """Adjoint-consistent ISPH projection (3D)."""
    div_star = pair_div_3d(pos, u_star, vol, pairs, h, box)
    p, it = poisson_adjoint_3d(pos, -(rho / dt) * div_star, vol, pairs, h,
                               box, rel_tol=rel_tol, max_iter=max_iter)
    u = u_star - (dt / rho) * adjoint_grad_3d(pos, p, vol, pairs, h, box)
    div_new = pair_div_3d(pos, u, vol, pairs, h, box)
    scale = torch.linalg.vector_norm(div_star).clamp_min(1e-300)
    return u, p, {"cg_iter": it,
                  "div_ratio": float(torch.linalg.vector_norm(div_new) / scale)}

# ---- Test 1: adjointness defect (should be ~round-off) ----
dx = 0.1
pos = R.lattice_positions_3d(box, dx)
vol = torch.full((pos.shape[0],), box**3/pos.shape[0], dtype=torch.float64)
h = 1.2*dx
pairs = R.periodic_pairs_3d(pos, 2.0*h, box)
g = torch.Generator().manual_seed(0)
u = torch.randn((pos.shape[0], 3), generator=g, dtype=torch.float64)
q = torch.randn((pos.shape[0],), generator=g, dtype=torch.float64)
lhs = (pair_div_3d(pos, u, vol, pairs, h, box) * q).sum()
rhs = (u * (-adjoint_grad_3d(pos, q, vol, pairs, h, box))).sum()
defect = float((lhs - rhs).abs() / lhs.abs().clamp_min(1e-300))
print(f"[T1] adjointness defect: {defect:.3e}  (should be ~round-off)")

# ---- Test 2: projection reduces divergence on a smooth field ----
K = 2.0*math.pi/box
u = torch.stack([
    torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1]),
    -torch.cos(K*pos[:,0])*torch.sin(K*pos[:,1]),
    0.3*torch.sin(K*pos[:,2]),
], dim=-1)
u = u.clone()
u[:,0] = u[:,0]*(1.0 + 0.2*torch.sin(3.0*K*pos[:,1]))
before = float(pair_div_3d(pos, u, vol, pairs, h, box).pow(2).mean().sqrt())
u_p, _p, info = project_adjoint_3d(pos, u, vol, pairs, h, box, 1000.0, 1e-3)
after = float(pair_div_3d(pos, u_p, vol, pairs, h, box).pow(2).mean().sqrt())
print(f"[T2] smooth field: div before={before:.5f} after={after:.5f} "
      f"ratio={after/before:.5f}  (should be << 1)")

# ---- Test 3: vortex ring IC, repeated projection ----
vel = R.vortex_ring_velocity_3d(pos, box, Rr, r0, Gamma)
u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
div0 = float(pair_div_3d(pos, vel, vol, pairs, h, box).pow(2).mean().sqrt())
print(f"[T3] vortex IC: u_max={u0max:.3f}  |div|_rms={div0:.5f}")
u = vel.clone()
for k in range(6):
    u, _p, info = project_adjoint_3d(pos, u, vol, pairs, h, box, 1000.0, 1e-3)
    dk = float(pair_div_3d(pos, u, vol, pairs, h, box).pow(2).mean().sqrt())
    umax = float(torch.linalg.vector_norm(u, dim=-1).max())
    print(f"     proj {k+1}: |div|_rms={dk:.5f}  u_max={umax:.4f}  "
          f"div_ratio={info['div_ratio']:.2e}  cg={info['cg_iter']}")
