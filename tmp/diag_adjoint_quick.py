#!/usr/bin/env python3
"""Quick adjointness defect test (single-sum operators only)."""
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
vol = torch.full((pos.shape[0],), box**3/pos.shape[0], dtype=torch.float64)
h = 1.2*dx
pairs = R.periodic_pairs_3d(pos, 2.0*h, box)

def _pair_geom_3d(pos, pairs, h, box):
    i, j = pairs.unbind(dim=1)
    delta = pos[i] - pos[j]
    delta = delta - box * torch.round(delta / box)
    gw = R.cubic_spline_gradient_3d(delta, h)
    return i, j, gw

def pair_div_3d(pos, u, vol, pairs, h, box):
    n = pos.shape[0]
    i, j, gw = _pair_geom_3d(pos, pairs, h, box)
    du = ((u[j] - u[i]) * gw).sum(dim=1)
    out = torch.zeros(n, dtype=u.dtype, device=u.device)
    out = out.index_add(0, i, vol[j] * du)
    out = out.index_add(0, j, vol[i] * du)
    return out

def adjoint_grad_3d(pos, p, vol, pairs, h, box):
    n = pos.shape[0]
    i, j, gw = _pair_geom_3d(pos, pairs, h, box)
    coef = vol[j] * p[i] + vol[i] * p[j]
    contrib = coef[:, None] * gw
    out = torch.zeros((n, 3), dtype=p.dtype, device=p.device)
    out = out.index_add(0, i, contrib)
    out = out.index_add(0, j, -contrib)
    return out

# T1: adjointness defect
g = torch.Generator().manual_seed(0)
u = torch.randn((pos.shape[0], 3), generator=g, dtype=torch.float64)
q = torch.randn((pos.shape[0],), generator=g, dtype=torch.float64)
t0 = time.time()
lhs = (pair_div_3d(pos, u, vol, pairs, h, box) * q).sum()
rhs = (u * (-adjoint_grad_3d(pos, q, vol, pairs, h, box))).sum()
defect = float((lhs - rhs).abs() / lhs.abs().clamp_min(1e-300))
print(f"[T1] adjointness defect: {defect:.3e}  (should be ~round-off)  wall={time.time()-t0:.1f}s")

# T2: compare with the benchmark's renormalized operators
b, _ = R.kernel_moments_3d(pos, vol, pairs, h, box)
print(f"[T2] b (renormaliser): min={float(b.min()):.4f} max={float(b.max()):.4f} "
      f"mean={float(b.mean()):.4f}  (constant on a lattice?)")

# T3: does the un-renormalized divergence reproduce the analytic div of a smooth field?
K = 2.0*math.pi/box
# u = (sin(Kx)cos(Ky), -cos(Kx)sin(Ky), 0) is solenoidal: div = 0
u_smooth = torch.stack([
    torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1]),
    -torch.cos(K*pos[:,0])*torch.sin(K*pos[:,1]),
    torch.zeros_like(pos[:,0]),
], dim=-1)
div_num = pair_div_3d(pos, u_smooth, vol, pairs, h, box)
print(f"[T3] div of solenoidal field: rms={float(div_num.pow(2).mean().sqrt()):.3e} "
      f"(should be ~0)")

# T4: gradient of a smooth scalar vs analytic
p = torch.sin(K*pos[:,0])*torch.cos(K*pos[:,1])
gp = adjoint_grad_3d(pos, p, vol, pairs, h, box)
# analytic grad: (K cos(Kx)cos(Ky), -K sin(Kx)sin(Ky), 0)
gp_exact = torch.stack([
    K*torch.cos(K*pos[:,0])*torch.cos(K*pos[:,1]),
    -K*torch.sin(K*pos[:,0])*torch.sin(K*pos[:,1]),
    torch.zeros_like(pos[:,0]),
], dim=-1)
rel = float((gp - gp_exact).norm() / gp_exact.norm())
print(f"[T4] adjoint grad vs analytic: rel_err={rel:.4f}  (should be small)")
