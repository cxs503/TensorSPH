#!/usr/bin/env python3
"""Quick c0 sweep: measure profile at t=0.05 with c0=1e-6 vs c0=20."""
import sys, math
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05
def tanh_profile(x): return -U*np.tanh(U*x/(2*nu))

def run(dx, t_end, c0):
    cfg = WCSPHConfig(dim=2, dx=dx, h_factor=1.3, kernel='quintic', rho0=rho0, c0=c0,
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
        if sol.state.time >= t_end: break
    p = sol.state.pos[:,0].numpy(); v = sol.state.vel[:,0].numpy()
    py = sol.state.pos[:,1].numpy(); rho = sol.state.rho.numpy()
    row = np.abs(py) < 0.5*dx
    x_grid = np.linspace(0, 0.1, 200)
    prof = np.array([v[np.abs(p-xq)<0.6*dx].mean() if (np.abs(p-xq)<0.6*dx).any() else np.nan for xq in x_grid])
    prof = np.interp(x_grid, x_grid[~np.isnan(prof)], prof[~np.isnan(prof)])
    ref = tanh_profile(x_grid)
    l2 = np.sqrt(np.trapezoid((prof-ref)**2, x_grid)) / np.sqrt(np.trapezoid(ref**2, x_grid))
    # half width via interpolation
    half = None
    for k in range(1, len(x_grid)):
        if abs(prof[k]) >= 0.5*U and abs(prof[k-1]) < 0.5*U:
            pass
    # find crossing by linear interp
    for k in range(1, len(x_grid)):
        if abs(prof[k-1]) < 0.5*U and abs(prof[k]) >= 0.5*U:
            x0, x1 = x_grid[k-1], x_grid[k]
            u0, u1 = abs(prof[k-1]), abs(prof[k])
            half = x0 + (0.5*U - u0)/(u1 - u0)*(x1 - x0)
            break
    print(f"c0={c0}: t={sol.state.time:.4f} steps={sol.state.steps} max_comp={sol.state.max_compression:.2f} "
          f"L2[0,0.1]={l2:.4f} half={half:.5f} (ref {2*nu*math.atanh(0.5)/U:.5f})")
    for xq in [0.0, 0.01, 0.02, 0.05]:
        m = np.abs(p-xq)<0.6*dx
        got = v[m].mean() if m.any() else np.nan
        r = tanh_profile(np.array([xq]))[0]
        print(f"  x={xq}: got={got:.6f} ref={r:.6f} rel={abs(got-r)/abs(r) if abs(r)>1e-9 else abs(got):.4f}")

if __name__ == "__main__":
    for c0 in [1e-6, 20.0]:
        run(0.005, 0.05, c0)
