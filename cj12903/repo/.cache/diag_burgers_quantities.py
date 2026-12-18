#!/usr/bin/env python3
"""Measure all 5 reference quantities at t=0.02/0.05/0.1 with the factor-2
fix, using the corrected half-width (first x>0 where |u|>=0.5U)."""
import sys, math
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05
def tanh_profile(x): return -U*np.tanh(U*x/(2*nu))

def run(dx, t_end):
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
        if sol.state.time >= t_end: break
    p = sol.state.pos[:,0].numpy(); v = sol.state.vel[:,0].numpy()
    py = sol.state.pos[:,1].numpy(); rho = sol.state.rho.numpy()
    row = np.abs(py) < 0.5*dx
    # profile on fine grid
    x_grid = np.linspace(-L/2+dx, L/2-dx, 200)
    prof = np.array([v[np.abs(p-xq)<0.6*dx].mean() if (np.abs(p-xq)<0.6*dx).any() else np.nan for xq in x_grid])
    prof = np.interp(x_grid, x_grid[~np.isnan(prof)], prof[~np.isnan(prof)])
    # quantities
    def _at(xq):
        m = np.abs(x_grid-xq) < 0.6*(x_grid[1]-x_grid[0])
        return float(np.median(prof[m])) if m.any() else None
    half = None
    for k, xq in enumerate(x_grid):
        if xq > 0 and abs(prof[k]) >= 0.5*U:
            half = float(xq); break
    got = {"u_at_shock_centre_x_0": _at(0.0), "u_at_x_0.01": _at(0.01),
           "u_at_x_0.02": _at(0.02), "u_at_x_0.05": _at(0.05),
           "shock_half_width_x_where_abs_u_0.5U": half}
    ref = {"u_at_shock_centre_x_0": 0.0, "u_at_x_0.01": tanh_profile(np.array([0.01]))[0],
           "u_at_x_0.02": tanh_profile(np.array([0.02]))[0], "u_at_x_0.05": tanh_profile(np.array([0.05]))[0],
           "shock_half_width_x_where_abs_u_0.5U": 2*nu*math.atanh(0.5)/U}
    rel = {}
    for q in ref:
        r, g = ref[q], got[q]
        if g is None: rel[q] = None
        elif abs(r) < 1e-12: rel[q] = abs(g)/U
        else: rel[q] = abs(g-r)/abs(r)
    # L2
    mask = (x_grid >= 0) & (x_grid <= 0.1)
    xl, ul = x_grid[mask], prof[mask]
    l2 = np.sqrt(np.trapezoid((ul-tanh_profile(xl))**2, xl)) / np.sqrt(np.trapezoid(tanh_profile(xl))**2)
    print(f"t={t_end}: steps={sol.state.steps} max_comp={sol.state.max_compression:.2f} L2={l2:.4f}")
    for q in ref:
        print(f"  {q}: got={got[q]} ref={ref[q]} rel={rel[q]:.4f}" if rel[q] is not None else f"  {q}: got={got[q]} ref={ref[q]} rel=None")
    return rel, l2

import math
if __name__ == "__main__":
    for t in [0.02, 0.05, 0.1]:
        run(0.005, t)
