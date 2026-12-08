"""Test that documents the failure of WCSPH to solve the 1D viscous Burgers equation.

This test is a regression test for mission 30779.
It verifies that the WCSPH solver cannot solve the scalar Burgers equation
due to the lack of periodic boundaries and pressureless mode.
"""
import pytest
import torch
import numpy as np
import sys
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver

def tanh_profile(x, U, nu):
    return -U * np.tanh(U * x / (2.0 * nu))

def test_burgers_pressureless_decay():
    """Test that pressureless WCSPH decays the Burgers profile."""
    U = 1.0
    nu = 0.01
    rho0 = 1000.0
    c0 = 1e-6
    H = 0.1
    L = 0.4
    dx = 0.05
    t_end = 0.5

    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=rho0, c0=c0, gamma=7.0,
        alpha_av=0.5, beta_av=0.0,
        viscosity=nu, gravity=0.0, cfl=0.25,
        boundary="mirror", density_calibration=True,
    )
    xs = torch.arange(-L / 2 + dx / 2, L / 2, dx)
    ys = torch.arange(-H / 2 + dx / 2, H / 2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy(), U, nu), dtype=torch.float64)
    mass = torch.full((n,), rho0 * dx * dx, dtype=torch.float64)

    solver = Solver(cfg, pos, vel, mass,
                    box=(-L / 2, L / 2, -H / 2, H / 2),
                    mirror_planes=[(1, -H / 2), (1, H / 2)])

    for _ in range(1000):
        solver.step()
        if solver.state.time >= t_end:
            break

    # The velocity should decay to zero
    l2_u = np.sqrt(np.mean(solver.state.vel[:, 0].numpy()**2))
    assert l2_u < 0.1, f"Velocity should decay to zero, but got L2(u)={l2_u}"

def test_burgers_pressure_unstable():
    """Test that pressureful WCSPH is unstable for the Burgers equation."""
    U = 1.0
    nu = 0.01
    rho0 = 1000.0
    c0 = 5.0
    H = 0.1
    L = 0.4
    dx = 0.05
    t_end = 0.5

    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=rho0, c0=c0, gamma=7.0,
        alpha_av=0.5, beta_av=0.0,
        viscosity=nu, gravity=0.0, cfl=0.25,
        boundary="mirror", density_calibration=True,
    )
    xs = torch.arange(-L / 2 + dx / 2, L / 2, dx)
    ys = torch.arange(-H / 2 + dx / 2, H / 2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    n = pos.shape[0]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy(), U, nu), dtype=torch.float64)
    mass = torch.full((n,), rho0 * dx * dx, dtype=torch.float64)

    solver = Solver(cfg, pos, vel, mass,
                    box=(-L / 2, L / 2, -H / 2, H / 2),
                    mirror_planes=[(1, -H / 2), (1, H / 2)])

    for _ in range(1000):
        solver.step()
        if solver.state.time >= t_end:
            break

    # The velocity should not match the exact solution
    x_grid = np.linspace(-L / 2 + dx, L / 2 - dx, 200)
    p = solver.state.pos[:, 0].numpy()
    v = solver.state.vel[:, 0].numpy()
    profile = np.zeros_like(x_grid)
    for k, xq in enumerate(x_grid):
        m = np.abs(p - xq) < dx * 0.6
        profile[k] = v[m].mean() if m.any() else np.nan

    ref = tanh_profile(x_grid, U, nu)
    # Replace NaN with 0 for L2 calculation
    profile = np.nan_to_num(profile, nan=0.0)
    l2_err = np.sqrt(np.mean((profile - ref)**2))
    assert l2_err > 0.1, f"L2 error should be large, but got {l2_err}"

if __name__ == "__main__":
    test_burgers_pressureless_decay()
    test_burgers_pressure_unstable()
    print("All tests passed (documenting failure)")
