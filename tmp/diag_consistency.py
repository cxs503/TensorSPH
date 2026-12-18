#!/usr/bin/env python3
"""Diagnose: does the ISPH projection reduce or AMPLIFY divergence?

If div(grad p) != -L p (operator inconsistency), the projection amplifies
divergence -> the observed blow-up.
"""
import sys, math
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "SPH-VORTEX-RING-3D"))
import torch
import run as R

torch.manual_seed(0)
box = 1.0
dx = 0.05
N = int(round(box / dx))
pos = R.lattice_positions_3d(box, dx)
n = pos.shape[0]
vol = torch.full((n,), box**3 / n, dtype=torch.float64)
h = 1.2 * dx
pairs = R.periodic_pairs_3d(pos, 2.0 * h, box)

# --- Test 1: a field with KNOWN divergence: u = (x, y, z) -> div = 3 ---
u = pos.clone()
div_true = 3.0
div_num = R.divergence_3d(pos, u, vol, pairs, h, box)
print(f"[T1] div(u=(x,y,z)): true={div_true:.4f}  numeric_mean={div_num.mean():.4f}  "
      f"rel_err={abs(div_num.mean()/div_true-1):.3f}")

# --- Test 2: does the projection REMOVE divergence? ---
# Take a random smooth field, project it, compare div before/after.
g = torch.Generator().manual_seed(1)
# smooth random field via low-freq sine modes
kx = torch.tensor([1.0, 2.0, 0.0])
u_rand = torch.stack([
    torch.sin(2*math.pi*kx[0]*pos[:,0]/box) + 0.5*torch.sin(2*math.pi*kx[1]*pos[:,1]/box),
    torch.sin(2*math.pi*kx[1]*pos[:,1]/box) - 0.5*torch.sin(2*math.pi*kx[0]*pos[:,2]/box),
    0.3*torch.sin(2*math.pi*kx[2]*pos[:,2]/box),
], dim=-1)
div_before = R.divergence_3d(pos, u_rand, vol, pairs, h, box)
u_proj, p = R.project_3d(pos, u_rand, vol, pairs, h, box, rho=1000.0, dt=1e-3)
div_after = R.divergence_3d(pos, u_proj, vol, pairs, h, box)
print(f"[T2] projection on smooth field: |div|_rms before={div_before.pow(2).mean().sqrt():.5f}  "
      f"after={div_after.pow(2).mean().sqrt():.5f}  "
      f"ratio={div_after.pow(2).mean().sqrt()/div_before.pow(2).mean().sqrt():.3f}")

# --- Test 3: consistency div(grad p) vs -L p for a random p ---
p_rand = torch.sin(2*math.pi*pos[:,0]/box)*torch.cos(2*math.pi*pos[:,1]/box)
grad_p = R.gradient_3d(pos, p_rand, vol, pairs, h, box)
div_grad_p = R.divergence_3d(pos, grad_p, vol, pairs, h, box)
Lp = R.laplacian_3d(pos, p_rand, vol, pairs, h, box)
# consistency requires div(grad p) == -L p  (L is +ve graph laplacian)
resid = (div_grad_p + Lp)
print(f"[T3] consistency div(grad p) + L p:  rms={resid.pow(2).mean().sqrt():.5f}  "
      f"|Lp|_rms={Lp.pow(2).mean().sqrt():.5f}  "
      f"rel={resid.pow(2).mean().sqrt()/Lp.pow(2).mean().sqrt():.3f}")

# --- Test 4: repeated projection on the ACTUAL vortex-ring IC (the real case) ---
Rr, r0, Gamma = 0.1, 0.01, 1.0
vel = R.vortex_ring_velocity_3d(pos, box, Rr, r0, Gamma)
u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
print(f"[T4] vortex-ring IC: u_max={u0max:.3f}")
div0 = R.divergence_3d(pos, vel, vol, pairs, h, box)
print(f"     initial |div|_rms={div0.pow(2).mean().sqrt():.5f}  max={div0.abs().max():.5f}")
u = vel.clone()
for k in range(6):
    u, _ = R.project_3d(pos, u, vol, pairs, h, box, rho=1000.0, dt=1e-3)
    dk = R.divergence_3d(pos, u, vol, pairs, h, box)
    umax = float(torch.linalg.vector_norm(u, dim=-1).max())
    print(f"     proj {k+1}: |div|_rms={dk.pow(2).mean().sqrt():.5f}  u_max={umax:.4f}")
