#!/usr/bin/env python3
"""Compare 2D vs 3D operator consistency (div(grad p) + L p)."""
import sys, math
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import torch
torch.set_default_dtype(torch.float64)

# ---- 2D (main solver) ----
from tensorsph.isph_periodic import (divergence, gradient, laplacian,
                                     periodic_pairs, project)
L = 1.0
for hf in (1.2, 1.3):
    for dim, dx in ((2, 0.05), (3, 0.05)):
        n = int(round(L / dx))
        line = (torch.arange(n, dtype=torch.float64) + 0.5) * dx
        if dim == 2:
            gx, gy = torch.meshgrid(line, line, indexing="xy")
            pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
        else:
            gx, gy, gz = torch.meshgrid(line, line, line, indexing="xy")
            pos = torch.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), dim=-1)
        vol = torch.full((pos.shape[0],), L**dim / pos.shape[0], dtype=torch.float64)
        h = hf * dx
        pairs = periodic_pairs(pos, 2.0 * h, L)
        # smooth p
        K = 2.0 * math.pi / L
        p = torch.sin(K * pos[:, 0]) * torch.cos(K * pos[:, 1])
        gp = gradient(pos, p, vol, pairs, h, L)
        dgp = divergence(pos, gp, vol, pairs, h, L)
        Lp = laplacian(pos, p, vol, pairs, h, L)
        resid = (dgp + Lp)
        rel = float(resid.pow(2).mean().sqrt() / Lp.pow(2).mean().sqrt())
        # projection on a compressible smooth field
        u = torch.stack([
            torch.sin(K * pos[:, 0]) * torch.cos(K * pos[:, 1]),
            -torch.cos(K * pos[:, 0]) * torch.sin(K * pos[:, 1]),
        ] + ([0.3 * torch.sin(K * pos[:, 2])] if dim == 3 else []), dim=-1)
        u = u.clone()
        u[:, 0] = u[:, 0] * (1.0 + 0.2 * torch.sin(3.0 * K * pos[:, 1]))
        before = float(divergence(pos, u, vol, pairs, h, L).pow(2).mean().sqrt())
        u_p, _p, info = project(pos, u, vol, pairs, h, L, 1000.0, 1e-3)
        after = float(divergence(pos, u_p, vol, pairs, h, L).pow(2).mean().sqrt())
        print(f"dim={dim} hf={hf}: consistency_rel={rel:.4f}  "
              f"proj_div_ratio={after/before:.4f}  (N={pos.shape[0]})")
