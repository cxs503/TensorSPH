#!/usr/bin/env python3
import sys, math
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "SPH-VORTEX-RING-3D"))
import torch
import run as R

box = 1.0; dx = 0.05
pos = R.lattice_positions_3d(box, dx)
n = pos.shape[0]
vol = torch.full((n,), box**3/n, dtype=torch.float64)
h = 1.2*dx
pairs = R.periodic_pairs_3d(pos, 2.0*h, box)

i, j, delta, gw = R.pair_geometry_3d(pos, pairs, h, box)
rdot = (delta*gw).sum(dim=1)
print("pairs:", pairs.shape[0], " rdot: min=%.4g max=%.4g mean=%.4g" % (rdot.min(), rdot.max(), rdot.mean()))
print("  (expect rdot<0 everywhere for a decaying kernel)")

b, a = R.kernel_moments_3d(pos, vol, pairs, h, box)
print("b: min=%.4g max=%.4g mean=%.4g  (clamped floor 1e-30)" % (b.min(), b.max(), b.mean()))
print("  frac b at floor:", float((b<=1e-29).float().mean()))

# manual divergence for u=(x,y,z)
u = pos.clone()
du = u[j]-u[i]
term = (du*gw).sum(dim=-1)
print("term=(du.gw): min=%.4g max=%.4g mean=%.4g" % (term.min(), term.max(), term.mean()))
out = torch.zeros(n, dtype=pos.dtype)
out = out.index_add(0, i, term*vol[j]/b[i])
out = out.index_add(0, j, -term*vol[i]/b[j])
print("manual div mean=%.6g" % out.mean())

# check: is gw actually the gradient? test on a single known pair
# analytic dW/dr for cubic spline at q=0.5
r_test = 0.5*h
q = 0.5
sigma = 1.0/(math.pi*h**3)
# shape' for q<1: d/dq [1 -1.5q^2 +0.75q^3] = -3q +2.25q^2
dshape = -3*q + 2.25*q*q
dWdr = sigma * dshape / h
print("\nanalytic dW/dr at q=0.5: %.6g" % dWdr)
# numeric
x1 = torch.tensor([[0.0,0.0,0.0]]); x2 = torch.tensor([[r_test,0.0,0.0]])
gw_num = R.cubic_spline_gradient_3d(x1-x2, h)
print("numeric gw[0,0] (should = dW/dr): %.6g" % gw_num[0,0].item())
