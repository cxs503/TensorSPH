#!/usr/bin/env python3
"""Investigate 2D vs 3D inconsistency: test eta, h_factor, and the Laplacian form."""
import sys, math
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import torch
torch.set_default_dtype(torch.float64)
from tensorsph.isph_periodic import (divergence, gradient, laplacian,
                                     periodic_pairs, kernel_moments, pair_geometry)

L = 1.0
K = 2.0 * math.pi / L

def make_cloud(dim, dx):
    n = int(round(L / dx))
    line = (torch.arange(n, dtype=torch.float64) + 0.5) * dx
    if dim == 2:
        gx, gy = torch.meshgrid(line, line, indexing="xy")
        pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    else:
        gx, gy, gz = torch.meshgrid(line, line, line, indexing="xy")
        pos = torch.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), dim=-1)
    vol = torch.full((pos.shape[0],), L**dim / pos.shape[0], dtype=torch.float64)
    return pos, vol

def consistency(dim, dx, hf, eta_frac=0.1):
    pos, vol = make_cloud(dim, dx)
    h = hf * dx
    pairs = periodic_pairs(pos, 2.0 * h, L)
    p = torch.sin(K * pos[:, 0]) * torch.cos(K * pos[:, 1])
    gp = gradient(pos, p, vol, pairs, h, L)
    dgp = divergence(pos, gp, vol, pairs, h, L)
    # graph laplacian with custom eta
    i, j, delta, gw = pair_geometry(pos, pairs, h, L)
    r2 = (delta * delta).sum(dim=1)
    rdot = (delta * gw).sum(dim=1)
    eta = eta_frac * h
    coef = -2.0 * (0.5 * (vol[i] + vol[j])) * rdot / (r2 + eta * eta)
    Lp = torch.zeros(pos.shape[0], dtype=torch.float64)
    val = coef * (p[i] - p[j])
    Lp = Lp.index_add(0, i, val).index_add(0, j, -val)
    resid = (dgp + Lp)
    rel = float(resid.pow(2).mean().sqrt() / Lp.pow(2).mean().sqrt())
    return rel

print("=== 2D consistency (eta_frac=0.1) ===")
for hf in (1.2, 1.3):
    print(f"  hf={hf}: rel={consistency(2, 0.05, hf):.4f}")
print("=== 3D consistency (eta_frac=0.1) ===")
for hf in (1.2, 1.3):
    print(f"  hf={hf}: rel={consistency(3, 0.05, hf):.4f}")
print("=== 3D consistency, vary eta_frac ===")
for eta_frac in (0.0, 0.05, 0.1, 0.2, 0.5):
    print(f"  eta_frac={eta_frac}: rel={consistency(3, 0.05, 1.2, eta_frac):.4f}")
print("=== 2D consistency, vary eta_frac ===")
for eta_frac in (0.0, 0.05, 0.1, 0.2, 0.5):
    print(f"  eta_frac={eta_frac}: rel={consistency(2, 0.05, 1.2, eta_frac):.4f}")
