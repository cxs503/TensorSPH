#!/usr/bin/env python3
"""Quick diagnostic: compare (dim+2) vs factor-2 viscous operator on the
exact steady tanh Burgers profile (single force eval).

Pre-fix probe: uses the solver's own pair list and kernel to recompute the
viscous acceleration with a chosen factor, without touching the source.
"""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.wcsph.solver import WCSPHConfig, Solver
from tensorsph.wcsph import kernels

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05

def tanh_profile(x, U=U, nu=nu):
    return -U * np.tanh(U * x / (2.0 * nu))

def u_xx_analytic(x, U=U, nu=nu):
    th = U * x / (2.0 * nu)
    sech2 = 1.0 / np.cosh(th) ** 2
    return U**3 / (2.0 * nu**2) * sech2 * np.tanh(th)

def make_solver(dx):
    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=rho0, c0=1e-6, gamma=7.0,
        alpha_av=0.0, beta_av=0.0,
        viscosity=nu, gravity=0.0, cfl=0.25,
        boundary="none", density_calibration=True,
    )
    xs = torch.arange(-L/2 + dx/2, L/2, dx)
    ys = torch.arange(-H/2 + dx/2, H/2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy()), dtype=torch.float64)
    mass = torch.full((n,), rho0 * dx * dx, dtype=torch.float64)
    solver = Solver(cfg, pos, vel, mass,
                    periodic_box=(-L/2, L/2, -H/2, H/2))
    return solver

def visc_acc_factor(solver, factor):
    """Viscous acceleration with a chosen factor, using the solver's own
    pair list and kernel (same neighbour set as force())."""
    cfg = solver.cfg
    st = solver.state
    pos, vel, mass, h, _ = solver._assemble()
    pairs = solver.pairs(pos)
    i, j = pairs[:, 0], pairs[:, 1]
    n = st.n_fluid
    delta = pos[i] - pos[j]
    r = torch.linalg.vector_norm(delta, dim=1)
    eta2 = 0.01 * float(cfg.h0) ** 2
    _, grad = kernels.kernel_pairs(delta, float(cfg.h0), cfg.dim, cfg.kernel)
    fluid_pair = (i < n) & (j < n)
    ii, jj = i[fluid_pair], j[fluid_pair]
    dd = delta[fluid_pair]
    gg = grad[fluid_pair]
    rr = r[fluid_pair]
    lap = (dd * gg).sum(dim=1) / (rr.square() + eta2)
    rho = st.rho
    common = (factor * cfg.viscosity * lap).reshape(-1, 1) * (vel[ii] - vel[jj])
    acc = torch.zeros_like(pos)
    acc = acc.index_add(0, ii, common * (mass[jj] / rho[jj]).reshape(-1, 1))
    acc = acc.index_add(0, jj, -common * (mass[ii] / rho[ii]).reshape(-1, 1))
    return acc[:n]

for dx in [0.005, 0.0025, 0.00125]:
    solver = make_solver(dx)
    px = solver.state.pos[:, 0].numpy()
    py = solver.state.pos[:, 1].numpy()
    ref = nu * u_xx_analytic(px)
    row = np.abs(py) < 0.5 * dx
    for factor, label in [(4.0, "dim+2 (old)"), (2.0, "factor-2 (new)")]:
        acc = visc_acc_factor(solver, factor)
        ax = acc[:, 0].numpy()
        err = np.sqrt(np.mean((ax[row] - ref[row])**2)) / np.sqrt(np.mean(ref[row]**2))
        print(f"dx={dx}: {label}: L2_rel_err(visc vs nu*u_xx)={err:.4f}")
        for xq in [0.0, 0.01, 0.02]:
            m = np.abs(px - xq) < 0.6*dx
            if m.any():
                print(f"   x={xq}: got={ax[m].max():.4f} ref={nu*u_xx_analytic(xq):.4f}")
