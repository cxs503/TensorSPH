#!/usr/bin/env python3
"""Brute-force neighbor count vs cell_linked_pairs."""
import sys, math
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
h = 1.2*dx
cutoff = 2.0*h
pairs = R.periodic_pairs_3d(pos, cutoff, box)
i, j = pairs.unbind(dim=1)
cnt = torch.zeros(n, dtype=torch.long)
cnt = cnt.index_add(0, i, torch.ones_like(i)).index_add(0, j, torch.ones_like(j))

# brute force for a few particles
for idx in [0, 500, 123, 999]:
    center = pos[idx]
    bf = 0
    for k in range(n):
        if k == idx:
            continue
        delta = pos[k] - center
        delta = delta - box * torch.round(delta / box)
        r = float(delta.norm())
        if r <= cutoff:
            bf += 1
    print(f"particle {idx}: cell_linked={cnt[idx].item()}  brute_force={bf}")
