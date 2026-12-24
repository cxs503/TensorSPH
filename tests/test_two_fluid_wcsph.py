"""Regression tests: two-fluid WCSPH (per-particle reference density + mass).

Context (benchmark SPH-2D-DENSITY-CURRENT, anchor BENCH-SPH-2D-DENSITY-CURRENT):
a lock-exchange gravity current needs the *light* fluid to push back on the
heavy fluid. Before the fix the Tait equation of state used a single scalar
reference density (``cfg.rho0``), so a light fluid with rest density below
``cfg.rho0`` was clamped to zero pressure and could not push back; the front
could not reach the Benjamin (1968) speed. The fix adds two optional,
backward-compatible arguments:

* ``tait_pressure(rho, cfg, rho0_field)`` / ``rhs(..., rho0_field)``: a
  per-particle reference density, so each particle is measured against its own
  rest density.
* ``rhs(..., wall_mass_field)``: a per-wall-particle mass, so a wall touching
  two fluids does not inflate/deflate the lighter fluid's summation density.

Both calls raised ``TypeError`` before the fix (the arguments did not exist),
so these tests fail on the pre-fix tree and pass on the fixed tree.
"""
from __future__ import annotations

import torch

from tensorsph.droplet_impact import (
    Config,
    rhs,
    tait_pressure,
    wall_lattice,
)


def _cfg() -> Config:
    return Config(
        dx=0.01, h_factor=1.3, rho0=1000.0, sound_speed=20.0, gamma=7.0,
        gravity=0.0, viscosity=0.0, device="cpu",
        pool_width=1.0, pool_depth=0.1,
    )


def test_tait_pressure_per_particle_reference():
    """A light particle (rho0_i < cfg.rho0) at its *own* rest density has
    zero pressure; compressed, it follows the Tait law with its own reference.

    Pre-fix this call raised TypeError (no ``rho0_field`` argument) and the
    light fluid's pressure was clamped to zero by the heavy reference.
    """
    cfg = _cfg()
    rho1, rho2 = 1000.0, 500.0
    rho = torch.tensor([rho1, rho2, rho2 * 1.05])
    rho0_field = torch.tensor([rho1, rho2, rho2])
    p = tait_pressure(rho, cfg, rho0_field)
    # heavy at rest: p ~ 0
    assert p[0].item() < 1.0e-6
    # light at its own rest density: p ~ 0
    assert p[1].item() < 1.0e-6
    # light compressed 5%: p > 0 per the Tait law with rho2
    B2 = rho2 * cfg.sound_speed**2 / cfg.gamma
    expected = B2 * (1.05**cfg.gamma - 1.0)
    assert p[2].item() > 0.0
    assert abs(p[2].item() - expected) / expected < 1.0e-5  # float32


def test_tait_pressure_default_unchanged():
    """``rho0_field=None`` reproduces the scalar-reference behaviour exactly,
    including the (defective) clamping of a light fluid below ``cfg.rho0``."""
    cfg = _cfg()
    rho = torch.tensor([1000.0, 500.0, 1100.0])
    p_default = tait_pressure(rho, cfg)
    p_field = tait_pressure(rho, cfg, torch.full((3,), 1000.0))
    assert torch.allclose(p_default, p_field)
    # the light fluid below the scalar reference is clamped to zero (the defect
    # the per-particle reference removes)
    assert p_default[1].item() == 0.0
    assert p_default[2].item() > 0.0


def test_rhs_accepts_two_fluid_fields():
    """``rhs`` accepts ``rho0_field`` and ``wall_mass_field`` and returns a
    finite acceleration for a two-fluid state. Pre-fix both arguments raised
    TypeError."""
    cfg = _cfg()
    dev = torch.device("cpu")
    # two columns: a heavy particle and a light particle, one spacing apart.
    pos = torch.tensor([[0.5, 0.05], [0.51, 0.05]], dtype=torch.float32)
    mass = torch.tensor([1000.0, 500.0], dtype=torch.float32) * cfg.dx**2
    vel = torch.zeros_like(pos)
    rho0_field = torch.tensor([1000.0, 500.0], dtype=torch.float32)
    wall = wall_lattice(cfg, dev, top=cfg.pool_depth)
    wall_mass_field = torch.full((wall.shape[0],), 750.0 * cfg.dx**2,
                                 dtype=torch.float32)
    rho, pressure, acc = rhs(pos, vel, mass, cfg, wall=wall, dt=cfg.dt,
                             rho0_field=rho0_field,
                             wall_mass_field=wall_mass_field)
    assert torch.isfinite(acc).all()
    assert rho.shape == (2,)
    assert pressure.shape == (2,)


def test_rhs_wall_mass_field_validation():
    """``wall_mass_field`` is validated: wrong shape / non-positive is rejected,
    and it requires wall particles."""
    cfg = _cfg()
    dev = torch.device("cpu")
    pos = torch.tensor([[0.5, 0.05]], dtype=torch.float32)
    mass = torch.tensor([1000.0], dtype=torch.float32) * cfg.dx**2
    vel = torch.zeros_like(pos)
    wall = wall_lattice(cfg, dev, top=cfg.pool_depth)
    bad_shape = torch.full((3,), 1.0, dtype=torch.float32)
    try:
        rhs(pos, vel, mass, cfg, wall=wall, dt=cfg.dt,
            wall_mass_field=bad_shape)
        raise AssertionError("expected ValueError for wrong wall_mass_field shape")
    except ValueError:
        pass
    # requires wall particles
    try:
        rhs(pos, vel, mass, cfg, dt=cfg.dt,
            wall_mass_field=torch.full((1,), 1.0, dtype=torch.float32))
        raise AssertionError("expected ValueError for wall_mass_field without wall")
    except ValueError:
        pass
