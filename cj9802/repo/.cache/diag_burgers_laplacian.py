#!/usr/bin/env python3
"""Diagnostic: does the WCSPH viscous operator reproduce nu*u_xx for the
steady tanh Burgers profile in a 1D-in-2D thin channel?

We set up the exact steady profile u(x) = -U tanh(Ux/(2nu)) on a 2D lattice
(velocity only in x, uniform in y), call the WCSPH force() once, and compare
the viscous acceleration against the analytic nu*u_xx.  If the operator is
right, the profile is a fixed point of the *viscous* part (the advection is
handled by particle motion, so the total Du/Dt should be ~0).
"""
import sys, math
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.wcsph.solver import WCSPHConfig, Solver

U, nu, rho0 = 1.0, 0.01, 1000.0
L, H = 0.4, 0.05

def tanh_profile(x, U=U, nu=nu):
    return -U * np.tanh(U * x / (2.0 * nu))

def u_xx_analytic(x, U=U, nu=nu):
    th = U * x / (2.0 * nu)
    sech2 = 1.0 / np.cosh(th) ** 2
    return U**3 / (2.0 * nu**2) * sech2 * np.tanh(th)

for dx in [0.005, 0.0025, 0.00125]:
    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=rho0, c0=1e-6, gamma=7.0,
        alpha_av=0.0, beta_av=0.0,
        viscosity=nu, gravity=0.0, cfl=0.25,
        boundary="mirror", density_calibration=True,
    )
    xs = torch.arange(-L/2 + dx/2, L/2, dx)
    ys = torch.arange(-H/2 + dx/2, H/2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy()), dtype=torch.float64)
    mass = torch.full((n,), rho0 * (dx*dx if cfg.dim==2 else dx), dtype=torch.float64)
    solver = Solver(cfg, pos, vel, mass,
                    box=(-L/2, L/2, -H/2, H/2),
                    mirror_planes=[(1, -H/2), (1, H/2)],
                    periodic_box=(-L/2, L/2, -H/2, H/2))
    acc = solver.force(1e-6)   # one force eval; dt tiny so nothing moves
    ax = acc[:, 0].numpy()
    px = pos[:, 0].numpy()
    # analytic nu*u_xx at each particle
    ref = nu * u_xx_analytic(px)
    # compare on the central row (y ~ 0) to avoid mirror edge effects
    py = pos[:, 1].numpy()
    row = np.abs(py) < 0.5 * dx
    # L2 rel error over the whole row
    err = np.sqrt(np.mean((ax[row] - ref[row])**2)) / np.sqrt(np.mean(ref[row]**2))
    # also check the sign / magnitude at a few probe points
    print(f"dx={dx}: n={n}, row_n={row.sum()}, "
          f"L2_rel_err(visc vs nu*u_xx)={err:.4f}")
    for xq in [0.0, 0.01, 0.02]:
        m = np.abs(px - xq) < 0.6*dx
        if m.any():
            print(f"   x={xq}: got_ax={ax[m].max():.4f} "
                  f"ref_nu_uxx={nu*u_xx_analytic(xq):.4f}")
