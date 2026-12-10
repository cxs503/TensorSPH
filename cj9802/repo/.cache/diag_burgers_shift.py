#!/usr/bin/env python3
"""Probe: factor-2 fix + Fickian de-clumping (particle shifting) on the
steady Burgers tanh profile.  Uses the solver's own periodic pair list and
quintic kernel for the concentration gradient.
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver
from tensorsph.wcsph import kernels

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05
def tanh_profile(x): return -U*np.tanh(U*x/(2*nu))

def regularize(sol, dt, strength=1.0, v_ref=1.0):
    """Fickian de-clumping: shift = -A grad C (Lind et al. 2012)."""
    cfg = sol.cfg
    st = sol.state
    pos = st.pos
    n = pos.shape[0]
    volume = st.mass / st.rho
    h = float(cfg.h0)
    pairs = sol.pairs(pos)
    # concentration (with self term)
    w0 = kernels.kernel_value(torch.zeros(n, dtype=pos.dtype, device=pos.device), h, cfg.dim, cfg.kernel)
    c = volume * w0
    if pairs.numel():
        i, j = pairs.unbind(dim=1)
        r = torch.linalg.vector_norm(pos[i] - pos[j], dim=1)
        w = kernels.kernel_value(r, h, cfg.dim, cfg.kernel)
        c = c.index_add(0, i, volume[j] * w)
        c = c.index_add(0, j, volume[i] * w)
    # concentration gradient (antisymmetric)
    grad = torch.zeros_like(pos)
    if pairs.numel():
        i, j = pairs.unbind(dim=1)
        _, gw = kernels.kernel_pairs(pos[i] - pos[j], h, cfg.dim, cfg.kernel)
        diff = (c[j] - c[i])[:, None] * gw
        grad = grad.index_add(0, i, volume[j, None] * diff)
        grad = grad.index_add(0, j, volume[i, None] * diff)
    A = strength * h * v_ref * dt
    shift = -A * grad
    # cap the shift at 0.25 h (Lind et al. 2012)
    mag = torch.linalg.vector_norm(shift, dim=1)
    cap = 0.25 * h
    scale = torch.clamp(cap / mag.clamp_min(1e-12), max=1.0)
    shift = shift * scale[:, None]
    st.pos = st.pos + shift
    # re-wrap periodic
    x0, x1, y0, y1 = sol.periodic_box
    Lx, Ly = x1 - x0, y1 - y0
    st.pos[:, 0] = ((st.pos[:, 0] - x0) % Lx) + x0
    st.pos[:, 1] = ((st.pos[:, 1] - y0) % Ly) + y0
    return shift

def run(dx, t_end, strength=1.0):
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
        dt = sol.step()
        regularize(sol, dt, strength=strength)
        if sol.state.time >= t_end: break
    p = sol.state.pos[:,0].numpy(); v = sol.state.vel[:,0].numpy()
    rho = sol.state.rho.numpy(); py = sol.state.pos[:,1].numpy()
    row = np.abs(py) < 0.5*dx
    x_grid = np.linspace(0, 0.1, 200)
    prof = np.array([v[np.abs(p-xq)<0.6*dx].mean() if (np.abs(p-xq)<0.6*dx).any() else np.nan for xq in x_grid])
    prof = np.interp(x_grid, x_grid[~np.isnan(prof)], prof[~np.isnan(prof)])
    ref = tanh_profile(x_grid)
    l2 = np.sqrt(np.trapezoid((prof-ref)**2, x_grid)) / np.sqrt(np.trapezoid(ref**2, x_grid))
    print(f"dx={dx} strength={strength}: t={sol.state.time:.4f} steps={sol.state.steps} "
          f"max_comp={sol.state.max_compression:.2f} L2[0,0.1]={l2:.4f}")
    for xq in [0.0, 0.01, 0.02, 0.05]:
        m = np.abs(p-xq)<0.6*dx
        got = v[m].mean() if m.any() else np.nan
        print(f"  x={xq}: got={got:.6f} ref={tanh_profile(np.array([xq]))[0]:.6f} "
              f"rel={abs(got-tanh_profile(np.array([xq]))[0])/abs(tanh_profile(np.array([xq]))[0]):.4f}")
    return l2

if __name__ == "__main__":
    for strength in [0.0, 0.5, 1.0, 2.0]:
        run(0.005, 0.1, strength)
