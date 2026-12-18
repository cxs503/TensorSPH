#!/usr/bin/env python3
"""Detailed profile + density diagnostic with the factor-2 fix."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05
def tanh_profile(x): return -U*np.tanh(U*x/(2*nu))

dx = 0.005
cfg = WCSPHConfig(dim=2, dx=dx, h_factor=1.3, kernel='quintic', rho0=rho0, c0=1e-6,
    gamma=7.0, alpha_av=0.0, beta_av=0.0, viscosity=nu, gravity=0.0, cfl=0.25,
    boundary='none', density_calibration=True)
xs = torch.arange(-L/2+dx/2, L/2, dx); ys = torch.arange(-H/2+dx/2, H/2, dx)
gx, gy = torch.meshgrid(xs, ys, indexing='xy')
pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
vel = torch.zeros_like(pos); vel[:,0] = torch.tensor(tanh_profile(pos[:,0].numpy()), dtype=torch.float64)
mass = torch.full((pos.shape[0],), rho0*dx*dx, dtype=torch.float64)
solver = Solver(cfg, pos, vel, mass, periodic_box=(-L/2,L/2,-H/2,H/2))
for _ in range(20000):
    solver.step()
    if solver.state.time >= 0.1: break

p = solver.state.pos[:,0].numpy(); v = solver.state.vel[:,0].numpy()
rho = solver.state.rho.numpy(); py = solver.state.pos[:,1].numpy()
# central row
row = np.abs(py) < 0.5*dx
print(f"t={solver.state.time:.4f} steps={solver.state.steps} max_comp={solver.state.max_compression:.2f}")
# sort by x
order = np.argsort(p[row])
xr = p[row][order]; vr = v[row][order]; rr = rho[row][order]
print("x, u_got, u_ref, rho/rho0:")
for k in range(0, len(xr), max(1, len(xr)//25)):
    x = xr[k]
    print(f"  {x:+.4f}  {vr[k]:+.4f}  {tanh_profile(np.array([x]))[0]:+.4f}  {rr[k]/rho0:.2f}")
# L2 over [0,0.1]
mask = (xr >= 0) & (xr <= 0.1)
xl, ul = xr[mask], vr[mask]
ref = tanh_profile(xl)
l2 = np.sqrt(np.trapezoid((ul-ref)**2, xl)) / np.sqrt(np.trapezoid(ref**2, xl))
print(f"L2[0,0.1]={l2:.4f}")
