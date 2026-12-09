#!/usr/bin/env python3
"""Measure individual quantities at t=0.05 with the factor-2 fix."""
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
sol = Solver(cfg, pos, vel, mass, periodic_box=(-L/2,L/2,-H/2,H/2))
for _ in range(20000):
    sol.step()
    if sol.state.time >= 0.05: break
p = sol.state.pos[:,0].numpy(); v = sol.state.vel[:,0].numpy()
py = sol.state.pos[:,1].numpy(); rho = sol.state.rho.numpy()
row = np.abs(py) < 0.5*dx
print(f't={sol.state.time:.4f} steps={sol.state.steps} max_comp={sol.state.max_compression:.2f}')
for xq in [0.0,0.01,0.02,0.05]:
    m = np.abs(p-xq)<0.6*dx
    got = v[m].mean() if m.any() else np.nan
    ref = tanh_profile(np.array([xq]))[0]
    print(f'  x={xq}: got={got:.6f} ref={ref:.6f} rel={abs(got-ref)/abs(ref):.4f}')
# half width: first x>0 where |u| >= 0.5U
order = np.argsort(p[row])
xs_ = p[row][order]; vs_ = v[row][order]
cross = None
for k in range(len(xs_)):
    if xs_[k] > 0 and abs(vs_[k]) >= 0.5*U:
        cross = xs_[k]; break
print(f'  half_width_cross: {cross} (ref 0.010986)')
