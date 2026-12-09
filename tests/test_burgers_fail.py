"""Regression test for the WCSPH Burgers-equation fixes (missions 30779/30896).

This test documents the *old* failure mode of the WCSPH solver on the
1-D viscous Burgers equation (mission 30779: pressureless WCSPH decayed
the steady tanh profile to ``u ~ 0``) and the *fix* landed in mission
30896 (the Morris factor-2 viscous Laplacian, which keeps the profile on
the tanh solution instead of decaying it).

The two checks:

1. ``test_burgers_pressureless_profile_maintained`` -- with the factor-2
   viscous Laplacian the pressureless WCSPH profile is *not* decayed to
   ``u ~ 0``: the L2 norm of the x-velocity stays well above the
   ``< 0.1`` decay threshold that the pre-fix solver hit.  (This is the
   inverted form of the old ``test_burgers_pressureless_decay``, which
   asserted ``l2_u < 0.1`` and now fails because the fix holds the
   profile up.)

2. ``test_burgers_pressure_unstable`` -- the pressureful (``c0 = 5``)
   WCSPH setup is still not a valid discretisation of the scalar Burgers
   equation (the pressure term flattens the profile, L2 error vs the
   exact tanh solution stays large); this documents the scope of the fix
   (pressureless operator balance only).
"""
import pytest
import torch
import numpy as np
import sys
sys.path.insert(0, 'src')
from tensorsph.wcsph.solver import WCSPHConfig, Solver

def tanh_profile(x, U, nu):
    return -U * np.tanh(U * x / (2.0 * nu))

def test_burgers_pressureless_profile_maintained():
    """"With the factor-2 viscous Laplacian the pressureless WCSPH profile
    is maintained (not decayed to u ~ 0): L2(u) stays above 0.2."""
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

    # The velocity profile must NOT decay to zero (the pre-fix solver
    # collapsed it to l2_u < 0.1; the factor-2 Laplacian holds it up).
    l2_u = np.sqrt(np.mean(solver.state.vel[:, 0].numpy()**2))
    assert l2_u > 0.2, (
        f"Profile decayed to L2(u)={l2_u} -- the factor-2 viscous "
        f"Laplacian is not holding the Burgers profile up."
    )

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
    test_burgers_pressureless_profile_maintained()
    test_burgers_pressure_unstable()
    print("All tests passed (documenting the factor-2 fix)")
