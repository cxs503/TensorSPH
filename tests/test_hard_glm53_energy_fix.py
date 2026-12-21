"""Regression tests for the hard_glm53 energy-conservation fix (mission m33624).

Covers the three components the fix is built from, all opt-in (the production
solver is untouched):

1. ``boundary_neutral.apply_boundary_neutral`` — the position projection is
   energy-neutral: the PE gain of a floor lift is paid by the lifted
   particle's kinetic energy, and with no penetration it is an exact no-op.
2. ``rhs_variant`` control — with the production flags the variant reproduces
   the production ``rhs`` bit for bit.
3. ``euler_xsph_case.run_case_xsph`` — with ``xsph_epsilon = 0`` it is
   bit-identical to the production ``run_case``; with ``xsph_epsilon > 0`` it
   damps the acoustic ringing (smaller KE) while conserving mass.
4. Reference audit — the exact initial energy E0 = 2 rho g a^3 by analytic
   integration and by Gauss-Legendre quadrature agree.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HARD = ROOT / "benchmarks" / "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK" / "hard_glm53"
for path in (str(ROOT / "src"), str(HARD)):
    if path not in sys.path:
        sys.path.insert(0, path)

from tensorsph.dam_break import DamBreakConfig, make_column, run_case  # noqa: E402
from tensorsph.droplet_impact import apply_boundary, wall_lattice  # noqa: E402
import boundary_neutral  # noqa: E402
import euler_xsph_case  # noqa: E402
from rhs_variant import rhs_variant  # noqa: E402
import reference_audit  # noqa: E402


def small_cfg(**kw) -> DamBreakConfig:
    a = 0.2
    cfg = DamBreakConfig(
        dx=2.0 * a / 16.0, pool_width=10.0 * a, column_width=a,
        column_height=2.0 * a, sound_speed=20.0, rho0=1000.0, gravity=9.81,
        viscosity=1.0e-6, max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False)
    for key, value in kw.items():
        setattr(cfg, key, value)
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(kw.pop("_seconds", 0.05) / cfg.dt))
    cfg.output_every = 10
    return cfg


def mechanical_energy(pos, vel, mass, g):
    ke = float(0.5 * (mass[:, None] * vel.square()).sum())
    pe = float((mass * g * pos[:, 1]).sum())
    return ke + pe


def test_boundary_neutral_lift_pays_with_kinetic_energy():
    """A clamped floor lift must not create mechanical energy.

    Realistic penetration speeds (the probe measured 0.2-0.4 m/s at depth
    ~1.3e-4 m) have 0.5 v^2 >> g d, so the lift is fully payable from the
    particle's own kinetic energy. (For v < sqrt(2 g d) the KE cannot cover
    the lift and a residual PE gain remains - documented limitation.)
    """
    cfg = small_cfg()
    d, v_pen = 1.3e-4, 0.3  # the measured r24 event scale
    pos = torch.tensor([[0.05, -d], [0.10, 0.05], [0.15, 0.05]])
    vel = torch.tensor([[0.0, -v_pen], [0.0, 0.0], [0.0, 0.0]])
    mass = torch.full((3,), 0.278)
    before = mechanical_energy(pos, vel, mass, cfg.gravity)
    pos_prod = pos.clone()
    vel_prod = vel.clone()
    apply_boundary(pos_prod, vel_prod, cfg)  # production: PE created
    prod_energy = mechanical_energy(pos_prod, vel_prod, mass, cfg.gravity)
    pos2 = torch.tensor([[0.05, -d], [0.10, 0.05], [0.15, 0.05]])
    vel2 = torch.tensor([[0.0, -v_pen], [0.0, 0.0], [0.0, 0.0]])
    boundary_neutral.apply_boundary_neutral(pos2, vel2, cfg)
    after = mechanical_energy(pos2, vel2, mass, cfg.gravity)
    assert after <= before + 1.0e-12, (
        f"neutral clamp created energy: {before} -> {after}")
    # production creates exactly m g d of new PE here
    assert prod_energy - before == pytest.approx(
        float(mass[0]) * cfg.gravity * d, rel=1.0e-4)
    # the lifted particle is at the same place in both
    assert float(pos2[0, 1]) == float(pos_prod[0, 1]) == 0.0
    # ... but the neutral one paid with kinetic energy
    assert float(vel2[0].square().sum()) < float(vel[0].square().sum())


def test_boundary_neutral_is_noop_without_penetration():
    cfg = small_cfg()
    torch.manual_seed(7)
    pos = torch.rand(50, 2) * torch.tensor([1.0, 0.3]) + torch.tensor([0.1, 0.01])
    vel = torch.randn(50, 2) * 0.1
    pos_before = pos.clone()
    vel_before = vel.clone()
    escaped = boundary_neutral.apply_boundary_neutral(pos, vel, cfg)
    assert escaped == 0
    assert torch.equal(pos, pos_before)
    assert torch.equal(vel, vel_before)


def test_rhs_variant_control_is_bit_identical():
    """wall_mode='adami' with the body term reproduces the production rhs."""
    cfg = small_cfg(_seconds=0.02)
    device = torch.device("cpu")
    positions, mass = make_column(cfg, device)
    wall = wall_lattice(cfg, device, top=cfg.tank_top())
    velocity = torch.zeros_like(positions)
    rho_a, p_a, acc_a = rhs_variant(positions, velocity, mass, cfg,
                                    pairs=None, wall=wall, dt=cfg.dt,
                                    wall_body_term=True, wall_mode="adami")
    from tensorsph.droplet_impact import rhs
    rho_b, p_b, acc_b = rhs(positions, velocity, mass, cfg, pairs=None,
                            wall=wall, dt=cfg.dt)
    assert torch.equal(rho_a, rho_b)
    assert torch.equal(p_a, p_b)
    assert torch.equal(acc_a, acc_b)


def test_euler_xsph_zero_is_bit_identical_to_production():
    cfg = small_cfg(_seconds=0.03)
    run_prod = run_case(cfg)
    cfg2 = small_cfg(_seconds=0.03)
    run_xsph0 = euler_xsph_case.run_case_xsph(cfg2)
    assert run_prod.kinetic_energy == run_xsph0.kinetic_energy
    assert run_prod.front == run_xsph0.front


def test_euler_xsph_damps_ringing_and_conserves_mass():
    cfg = small_cfg(_seconds=0.1)
    run_prod = run_case(cfg)
    cfg2 = small_cfg(_seconds=0.1)
    cfg2.xsph_epsilon = 0.02
    run_xsph = euler_xsph_case.run_case_xsph(cfg2)
    ke_prod = run_prod.kinetic_energy[-1]
    ke_xsph = run_xsph.kinetic_energy[-1]
    assert ke_xsph < ke_prod, "XSPH must damp the acoustic ringing"
    assert run_xsph.final_mass == run_prod.final_mass == run_prod.initial_mass
    assert run_xsph.escaped == 0


def test_reference_audit_two_routes_agree():
    analytic = reference_audit.analytic()
    numeric = reference_audit.numeric()
    assert abs(numeric - analytic) / analytic < 1.0e-12
    assert analytic == pytest.approx(156.96, rel=1.0e-12)


def test_fixed_solver_passes_energy_gate_short_window():
    """Smoke test: the patched loop keeps E/E0 <= 1.05 on a short run."""
    cfg = small_cfg(_seconds=0.2)
    cfg.density_diffusion = 0.1
    cfg.density_diffusion_form = "antuono"
    cfg.xsph_epsilon = 0.01
    run = euler_xsph_case.run_case_xsph(cfg)
    e0 = reference_audit.analytic()
    ratios = [(k + p) / e0 for k, p in zip(run.kinetic_energy,
                                           run.potential_energy)]
    assert max(ratios) <= 1.05
    assert ratios[-1] > 0.7
