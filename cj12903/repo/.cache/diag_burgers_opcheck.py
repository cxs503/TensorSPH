#!/usr/bin/env python3
"""Quick operator check: viscous acceleration vs nu*u_xx at dx=0.01 (factor-2 fix)."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05
def tanh_profile(x): return -U*np.tanh(U*x/(2*nu))
def u_xx_analytic(x):
    th = U*x/(2*nu); sech2 = 1.0/np.cosh(th)**2
    return U**3/(2*nu**2)*sech2*np.tanh(th)

for dx in [0.01, 0.005, 0.0025]:
    cfg = WCSPHConfig(dim=2, dx=dx, h_factor=1.3, kernel='quintic', rho0=rho0, c0=1e-6,
        gamma=7.0, alpha_av=0.0, beta_av=0.0, viscosity=nu, gravity=0.0, cfl=0.25,
        boundary='none', density_calibration=True)
    xs = torch.arange(-L/2+dx/2, L/2, dx); ys = torch.arange(-H/2+dx/2, H/2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing='xy')
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    vel = torch.zeros_like(pos); vel[:,0] = torch.tensor(tanh_profile(pos[:,0].numpy()), dtype=torch.float64)
    mass = torch.full((pos.shape[0],), rho0*dx*dx, dtype=torch.float64)
    sol = Solver(cfg, pos, vel, mass, periodic_box=(-L/2,L/2,-H/2,H/2))
    acc0 = sol.force(1e-6)
    ax = acc0[:,0].numpy(); px = pos[:,0].numpy()
    ref = nu*u_xx_analytic(px)
    err = np.sqrt(np.mean((ax-ref)**2)) / np.sqrt(np.mean(ref**2))
    print(f"dx={dx}: n={pos.shape[0]} op_L2_rel_err={err:.4f}")
