"""Regression test: the 3-D periodic ISPH projection must REDUCE the discrete
divergence, not amplify it.

Context
-------
``benchmarks/SPH-VORTEX-RING-3D`` (BENCH-SPH-VORTEX-RING-3D) failed round 1
(m33118) with a time-integration blow-up: ``u_max`` diverged from 6.6 m/s to
5.6e9 m/s in 22 steps.  Root cause (measured, m33189):

1. ``periodic_pairs_3d`` delegated to the *non-periodic* ``cell_linked_pairs``
   and silently dropped every neighbour across the torus boundary (16 vs 56
   neighbours for a corner particle on a 10^3 lattice).  The truncated stencil
   broke the operator consistency (measured ``div(grad p) + L p`` residual
   10.3x ``|L p|`` in 3-D vs 0.045 in 2-D).
2. The renormalised D/G pair (division by the first-moment ``b_i``) is not a
   discrete adjoint pair, so the ISPH step re-injected the leftover divergence
   every step (measured amplification factor 10.5 on a smooth field).

The fix (this branch): a true minimum-image pair search and the adjoint
pairing ``G = -D^T`` (see ``projection_adjoint`` module header for the
derivation).  After the fix the projection reduces the discrete divergence
(measured ratio 0.55 on a compressible smooth field; the adjointness defect
is at round-off, 3e-16).

This test pins the corrected behaviour on a small 3-D periodic lattice so a
future regression (e.g. re-introducing the non-periodic pair search or the
renormalised gradient) fails loudly instead of blowing up a 60-minute run.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "SPH-VORTEX-RING-3D" / "run.py"


@pytest.fixture(scope="module")
def vr():
    """Import the benchmark driver as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("vr_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vr_run"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cloud(vr):
    torch.set_default_dtype(torch.float64)
    box, dx = 1.0, 0.1
    pos = vr.lattice_positions_3d(box, dx)
    vol = torch.full((pos.shape[0],), box ** 3 / pos.shape[0], dtype=torch.float64)
    h = 1.2 * dx
    pairs = vr.periodic_pairs_3d(pos, 2.0 * h, box)
    return pos, vol, h, box, pairs


def test_periodic_pairs_see_all_torus_neighbours(cloud):
    """The pair search must be periodic: every particle on a clean lattice has
    the same (full) neighbour count.  The buggy non-periodic search gave 16
    for corner particles and 56 for interior ones."""
    pos, _vol, _h, _box, pairs = cloud
    i, j = pairs.unbind(dim=1)
    cnt = torch.zeros(pos.shape[0], dtype=torch.long)
    cnt = cnt.index_add(0, i, torch.ones_like(i))
    cnt = cnt.index_add(0, j, torch.ones_like(j))
    assert int(cnt.min()) == int(cnt.max()), \
        f"neighbour count varies {cnt.min()}..{cnt.max()}: non-periodic pair search"
    assert int(cnt.min()) >= 40, \
        f"only {int(cnt.min())} neighbours: torus boundary pairs are missing"


def test_dg_pair_is_discrete_adjoint(cloud):
    """<D u, q> == <u, -G q> to round-off: the divergence and the gradient used
    by the correction must be a Euclidean adjoint pair."""
    pos, vol, h, box, pairs = cloud
    g = torch.Generator().manual_seed(0)
    u = torch.randn((pos.shape[0], 3), generator=g, dtype=torch.float64)
    q = torch.randn((pos.shape[0],), generator=g, dtype=torch.float64)
    lhs = (vr_divergence(cloud, u) * q).sum()
    rhs = (u * (-vr_gradient(cloud, q))).sum()
    defect = float((lhs - rhs).abs() / lhs.abs().clamp_min(1e-300))
    assert defect < 1e-10, f"adjointness defect {defect:.3e} (renormalised pair?)"


def test_divergence_of_solenoidal_field_is_zero(cloud):
    """First-order consistency: the divergence of the exact solenoidal
    Taylor-Green field must vanish to round-off on the clean lattice."""
    pos, vol, h, box, pairs = cloud
    K = 2.0 * math.pi / box
    u = torch.stack((
        torch.sin(K * pos[:, 0]) * torch.cos(K * pos[:, 1]),
        -torch.cos(K * pos[:, 0]) * torch.sin(K * pos[:, 1]),
        torch.zeros_like(pos[:, 0]),
    ), dim=-1)
    rms = float(vr_divergence(cloud, u).pow(2).mean().sqrt())
    assert rms < 1e-10, f"div of solenoidal field {rms:.3e} (stencil truncated?)"


def test_projection_reduces_discrete_divergence(cloud):
    """The regression itself: projecting a deliberately compressible smooth
    field must REDUCE the discrete divergence.  Before the fix the 3-D
    projection amplified it by a factor of ~10 (the vortex-ring blow-up)."""
    pos, vol, h, box, pairs = cloud
    K = 2.0 * math.pi / box
    u = torch.stack((
        torch.sin(K * pos[:, 0]) * torch.cos(K * pos[:, 1]),
        -torch.cos(K * pos[:, 0]) * torch.sin(K * pos[:, 1]),
        0.3 * torch.sin(K * pos[:, 2]),
    ), dim=-1)
    u = u.clone()
    u[:, 0] = u[:, 0] * (1.0 + 0.2 * torch.sin(3.0 * K * pos[:, 1]))
    before = float(vr_divergence(cloud, u).pow(2).mean().sqrt())
    u_p, _p = vr_module().project_3d(pos, u, vol, pairs, h, box, 1000.0, 1e-3)
    after = float(vr_divergence(cloud, u_p).pow(2).mean().sqrt())
    assert after < before, \
        (f"projection amplified the divergence ({before:.4f} -> {after:.4f}); "
         f"the D/G pair is not adjoint-consistent")


def vr_divergence(cloud, u):
    pos, vol, h, box, pairs = cloud
    return vr_module().divergence_3d(pos, u, vol, pairs, h, box)


def vr_gradient(cloud, p):
    pos, vol, h, box, pairs = cloud
    return vr_module().gradient_3d(pos, p, vol, pairs, h, box)


def vr_module():
    return sys.modules["vr_run"]


def test_ring_propagates_with_advection():
    """The vortex ring must propagate: run_arm must advect the particles with
    the velocity (Lagrangian advection, ``pos += vel*dt``).

    Before the advection fix (m33189) the run_arm loop did viscous step +
    projection + Fickian shifting but never moved the particles with the
    velocity.  In a Lagrangian SPH the convective term is carried by the
    particle motion, so without it the ring has no mechanism to propagate:
    the z-centroid stayed frozen at 0.5 while the axial velocity was O(1) m/s.
    This test runs run_arm on a coarse lattice for a short time and asserts the
    z-centroid moves (the ring propagates).
    """
    torch.set_default_dtype(torch.float64)
    # Load the driver module directly (this test does not use the `vr` fixture).
    if "vr_run" not in sys.modules:
        spec = importlib.util.spec_from_file_location("vr_run", RUN_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["vr_run"] = mod
        spec.loader.exec_module(mod)
    vr = vr_module()
    box, R, r0, Gamma, nu, rho0 = 1.0, 0.1, 0.01, 1.0, 0.01, 1000.0
    dx = box / 5.0  # coarse: N=125, fast
    t_end = 0.01
    run = vr.run_arm(dx, R=R, r0=r0, Gamma=Gamma, nu=nu, box=box, rho0=rho0,
                     t_end=t_end, sample_times=[0.0, t_end])
    h = run["history"]
    z0, z1 = h[0]["z_centre"], h[-1]["z_centre"]
    # With advection the z-centroid moves at the ring speed (~3 m/s): over
    # t_end=0.01 s it moves ~0.03 m.  Without it (Fickian shifting only) the
    # movement is an order of magnitude smaller.
    assert abs(z1 - z0) > 5e-3, \
        (f"z-centroid frozen ({z0:.5f} -> {z1:.5f}): "
         f"run_arm does not advect the particles with the velocity")
