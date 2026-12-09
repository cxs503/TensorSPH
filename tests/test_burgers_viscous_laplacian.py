"""Regression test for the WCSPH viscous-Laplacian factor (mission 30896).

The 1-D viscous Burgers steady shock  u(x) = -U tanh(U x / (2 nu))  is a
fixed point of  u_t + u u_x = nu u_xx.  In the pressureless WCSPH frame the
particle acceleration is the material derivative, so on the exact steady
profile the SPH viscous force must reproduce the analytic ``nu * u_xx``.

The production operator used the kernel-second-derivative convention
``(dim + 2) * nu * (r.gradW)/(r^2+eta^2) * (v_j - v_i)`` (Morris et al.
1997).  In 2-D that overestimates ``nu * laplacian(v)`` by a factor
``(dim+2)/2 = 2``: a single force evaluation on the exact steady tanh
profile measured L2 relative error ~92-98 % against ``nu * u_xx`` (and the
error *grew* with resolution).  The corrected operator uses the Morris
factor ``2`` and measures 7.8 % @ ``dx = 0.005`` -> 4.5 % @ ``dx = 0.0025``,
converging with resolution.

This test fails on the pre-fix (``dim+2``) operator and passes on the
factor-2 operator -- it is the regression gate for the benchmark
``SPH-BURGERS-1D-VISCOUS``.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorsph.wcsph.solver import WCSPHConfig, Solver  # noqa: E402

U = 1.0
NU = 0.01
RHO0 = 1000.0
L = 0.4
H = 0.05
#: L2 relative-error ceiling for the viscous-operator check at dx=0.005.
#: The pre-fix (dim+2) operator measures ~0.92920 (92 %); the factor-2
#: operator measures ~0.078 (7.8 %) -- a factor-10 margin either side.
OP_L2_REL_ERR_CEILING = 0.20


def tanh_profile(x: np.ndarray) -> np.ndarray:
    return -U * np.tanh(U * x / (2.0 * NU))


def u_xx_analytic(x: np.ndarray) -> np.ndarray:
    th = U * x / (2.0 * NU)
    sech2 = 1.0 / np.cosh(th) ** 2
    return U ** 3 / (2.0 * NU ** 2) * sech2 * np.tanh(th)


def _viscous_operator_l2_rel_err(dx: float) -> float:
    """L2 relative error of the SPH viscous x-acceleration vs nu*u_xx on the
    exact steady tanh profile (one force evaluation, no time evolution)."""
    cfg = WCSPHConfig(
        dim=2, dx=dx, h_factor=1.3, kernel="quintic",
        rho0=RHO0, c0=1e-6, gamma=7.0,
        alpha_av=0.0, beta_av=0.0,
        viscosity=NU, gravity=0.0, cfl=0.25,
        boundary="none", density_calibration=True,
    )
    xs = torch.arange(-L / 2 + dx / 2, L / 2, dx)
    ys = torch.arange(-H / 2 + dx / 2, H / 2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.tensor(tanh_profile(pos[:, 0].numpy()),
                             dtype=torch.float64)
    mass = torch.full((pos.shape[0],), RHO0 * dx * dx, dtype=torch.float64)
    solver = Solver(cfg, pos, vel, mass,
                    periodic_box=(-L / 2, L / 2, -H / 2, H / 2))
    acc0 = solver.force(1e-6)
    ax = acc0[:, 0].numpy()
    px = pos[:, 0].numpy()
    ref = NU * u_xx_analytic(px)
    return float(np.sqrt(np.mean((ax - ref) ** 2))
                 / np.sqrt(np.mean(ref ** 2)))


def test_viscous_laplacian_factor2_reproduces_nu_u_xx():
    """The factor-2 Morris Laplacian reproduces nu*u_xx on the steady tanh
    profile within 20 % L2 relative error at dx=0.005 (pre-fix dim+2 form
    measures ~92 % and would fail this gate)."""
    err = _viscous_operator_l2_rel_err(0.005)
    assert err < OP_L2_REL_ERR_CEILING, (
        f"viscous operator L2 rel err {err:.3f} vs nu*u_xx on the steady "
        f"tanh profile exceeds the {OP_L2_REL_ERR_CEILING:.0%} regression "
        f"ceiling -- the Morris factor-2 Laplacian is not in effect."
    )


def test_viscous_laplacian_converges_with_resolution():
    """The factor-2 operator error decreases with resolution (the benchmark
    'convergence with resolution' requirement): dx=0.005 -> dx=0.0025 must
    not increase."""
    err_coarse = _viscous_operator_l2_rel_err(0.005)
    err_fine = _viscous_operator_l2_rel_err(0.0025)
    assert err_fine < err_coarse, (
        f"operator error grew with resolution: {err_coarse:.3f} @ dx=0.005 "
        f"-> {err_fine:.3f} @ dx=0.0025 (should converge)."
    )


if __name__ == "__main__":
    test_viscous_laplacian_factor2_reproduces_nu_u_xx()
    test_viscous_laplacian_converges_with_resolution()
    print("All regression tests passed (factor-2 viscous Laplacian).")
