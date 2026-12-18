#!/usr/bin/env python3
"""Check the lattice structure and the b (renormaliser) pattern."""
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
vol = torch.full((n,), box**3/n, dtype=torch.float64)
h = 1.2*dx
pairs = R.periodic_pairs_3d(pos, 2.0*h, box)

# count neighbors per particle
i, j = pairs.unbind(dim=1)
cnt = torch.zeros(n, dtype=torch.long)
cnt = cnt.index_add(0, i, torch.ones_like(i)).index_add(0, j, torch.ones_like(j))
print(f"neighbors: min={cnt.min()} max={cnt.max()} mean={float(cnt.float().mean()):.1f}")

# b values
b, a = R.kernel_moments_3d(pos, vol, pairs, h, box)
print(f"b: min={float(b.min()):.4f} max={float(b.max()):.4f} mean={float(b.mean()):.4f}")
print(f"b std={float(b.std()):.4f}")

# check: is the lattice really uniform?
# print the first few positions
print("first 5 positions:", pos[:5].tolist())
# check spacing
d = pos[1] - pos[0]
print("pos[1]-pos[0]:", d.tolist())

# check: what is the kernel support in units of dx?
print(f"2h/dx = {2.0*h/dx:.2f}")

# check: for a particle at the center, what are the neighbor distances?
# find a particle near the center
idx = n // 2
center = pos[idx]
dists = []
for k in range(n):
    if k == idx:
        continue
    delta = pos[k] - center
    delta = delta - box * torch.round(delta / box)
    r = float(delta.norm())
    if r < 2.0*h:
        dists.append(r)
dists.sort()
print(f"particle {idx} at {center.tolist()}: {len(dists)} neighbors")
print(f"  distances (in dx): {[f'{r/dx:.3f}' for r in dists[:15]]}")
