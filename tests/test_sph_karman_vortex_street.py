"""Regression tests for the SPH-KARMAN-VORTEX-STREET case (m31762).

The benchmark case is new in this branch; these tests pin the
case-construction invariants the verdict depends on.  The first test is
the regression test for the wall-ring placement defect found while
building the case: the cylinder wall rings must sit *inside* the solid,
at the radii of the lattice points the cylinder removed (the same
construction as the verified channel benchmarks, where the wall band
replaces the missing lattice rows).  With the rings placed outside the
exclusion radius instead, they add density on top of the intact fluid
lattice and the first fluid ring measured 1.52 rho0 (118 particles above
1.5 rho0); with the corrected placement every fluid particle starts
within [0.7, 1.3] rho0.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.droplet_impact import (  # noqa: E402
    Config,
    calibrated_particle_mass,
    rhs,
    wall_mass,
)


def _load_run():
    spec = importlib.util.spec_from_file_location(
        "kvs_run", REPO / "benchmarks" / "SPH-KARMAN-VORTEX-STREET" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kvs = _load_run()


def _small_case(dx=0.25, Lx=8.0, Ly=4.0, cx=2.0, cy=2.0, R=0.5):
    """Small periodic-channel case for the mechanics tests."""
    device = torch.device("cpu")
    h = 1.3 * dx
    cfg = Config(dx=dx, h_factor=1.3, rho0=1000.0, sound_speed=10.0,
                 viscosity=0.01, gravity=0.0, wall_friction=1.0,
                 density_calibration=True, device="cpu")
    fluid = kvs.build_fluid(dx, Lx, Ly, cx, cy, R, device)
    wall, cyl = kvs.build_walls(dx, Lx, Ly, cx, cy, R, device)
    fluid = kvs.clear_wall_clashes(fluid, wall, dx)
    n = fluid.shape[0]
    mass = torch.full((n,), calibrated_particle_mass(cfg, dx=dx),
                      device=device)
    vel = torch.zeros_like(fluid)
    vel[:, 0] = 1.0
    return cfg, fluid, wall, cyl, mass, vel, h, device


def test_wall_rings_inside_solid():
    """Cylinder wall rings sit inside the solid, at the removed-lattice radii."""
    dx = 0.05
    device = torch.device("cpu")
    fluid = kvs.build_fluid(dx, kvs.LX, kvs.LY, kvs.CYL_X, kvs.CYL_Y, kvs.R,
                            device)
    wall, cyl = kvs.build_walls(dx, kvs.LX, kvs.LY, kvs.CYL_X, kvs.CYL_Y,
                                kvs.R, device)
    centre = torch.tensor([kvs.CYL_X, kvs.CYL_Y], device=device)
    # fluid outside the exclusion radius
    d = (fluid - centre).norm(dim=1)
    assert bool((d >= kvs.R + 0.5 * dx - 1e-9).all())
    # rings inside the solid, one per layer, at R - (l - 0.5) dx
    rc = (wall[cyl] - centre).norm(dim=1)
    assert bool((rc < kvs.R).all())
    for layer in range(1, kvs.WALL_LAYERS + 1):
        r_target = kvs.R - (layer - 0.5) * dx
        in_ring = torch.isclose(rc, torch.full_like(rc, r_target),
                                atol=1e-9)
        assert int(in_ring.sum()) > 0
    # floor/ceiling bands outside the channel
    band = wall[:wall.shape[0] - cyl.shape[0]]
    assert bool(((band[:, 1] < 0) | (band[:, 1] > kvs.LY)).all())


def test_boundary_density_neutral():
    """Regression: the wall rings replace the removed lattice points.

    Before the ring-placement fix the first fluid ring around the
    cylinder measured 1.52 rho0 (118 particles above 1.5 rho0); the
    corrected placement keeps every fluid particle within
    [0.7, 1.3] rho0 at t = 0 (the ~0.76 floor is the two domain corners,
    where the kernel support is truncated by the channel corner).
    """
    cfg, fluid, wall, cyl, mass, vel, h, device = _small_case()
    pairs = kvs.build_periodic_pairs(fluid, wall, h, 8.0,
                                     cutoff=2.0 * h + 0.25 * h)
    rho, _, _ = rhs(fluid, vel, mass, cfg, pairs=pairs, wall=wall,
                    wrap_width=8.0)
    assert bool((rho > 0.7 * cfg.rho0).all()), float(rho.min())
    assert bool((rho < 1.3 * cfg.rho0).all()), float(rho.max())


def test_periodic_pairs_seam_uniqueness_and_wall_filter():
    """Seam interactions present, no duplicates, no wall-wall pairs."""
    Lx = 8.0
    h = 0.65
    # two fluid particles 0.5 apart *through the seam* (x = 0.25 / 7.75)
    fluid = torch.tensor([[0.25, 2.0], [7.75, 2.0], [4.0, 2.0]])
    wall = torch.tensor([[0.30, 2.0], [7.70, 2.0]])  # 0.4 apart via seam
    pairs = kvs.build_periodic_pairs(fluid, wall, h, Lx)
    got = {tuple(sorted(p)) for p in pairs.tolist()}
    assert (0, 1) in got, "seam fluid-fluid pair missing"
    n = fluid.shape[0]
    assert (0, n) in got or (1, n) in got, "seam fluid-wall pair missing"
    # no duplicates
    assert len(got) == pairs.shape[0]
    # no wall-wall pairs
    assert not any(i >= n and j >= n for i, j in got)
    # i < j ordering
    assert bool((pairs[:, 0] < pairs[:, 1]).all())


def test_cylinder_force_direction_and_symmetry():
    """Uniform flow past the cylinder: positive drag, near-zero lift.

    The initial state is symmetric about the channel centreline, so the
    lift must stay small while the drag is positive (flow direction).
    A broken wall construction (e.g. rings outside the solid, or a
    missing seam image) breaks the symmetry or the force balance and
    fails this test.
    """
    cfg, fluid, wall, cyl, mass, vel, h, device = _small_case()
    dt = 0.3 * h / cfg.sound_speed
    pairs_cache = kvs.PairCache(h, 8.0)
    fx = fy = 0.0
    for _ in range(30):
        pairs = pairs_cache.get(fluid, wall)
        rho, p, acc, loads = rhs(fluid, vel, mass, cfg, pairs=pairs,
                                 wall=wall, split=True, wrap_width=8.0)
        F = loads["reaction"][cyl].sum(dim=0)
        fx, fy = float(F[0]), float(F[1])
        vel = vel + dt * acc
        fluid = fluid + dt * vel
    assert fx > 0.0, f"drag must point with the flow, got {fx}"
    assert abs(fy) < 0.2 * fx, f"lift {fy} not small vs drag {fx}"


def test_strouhal_extraction_synthetic():
    """The FFT + parabolic-interpolation pipeline recovers a known frequency."""
    import numpy as np
    f = 0.164  # Hz
    t = np.arange(0.0, 8.0 / f, 1.0 / 50.0)
    sig = (np.sin(2.0 * np.pi * f * t)
           + 0.05 * np.random.default_rng(0).standard_normal(t.size))
    st, fp = kvs.strouhal_fft(t, sig, U=1.0, D=1.0)
    assert abs(st - 0.164) < 0.005, st
    st_c, f_c, n_c = kvs.strouhal_crossings(t, sig, U=1.0, D=1.0)
    assert abs(st_c - 0.164) < 0.02, st_c


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
