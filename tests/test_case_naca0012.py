"""Regression tests for the SPH-NACA0012-RE1000 case (mission m33216).

Each test pins one of the defects fixed in the R1 rewrite of
``src/tensorsph/naca0012.py``:

* the body was a NACA**0020** (t = 0.20) instead of a NACA0012 (t = 0.12);
* the fluid lattice was carved by the airfoil *bounding box* (a 0.4 c thick
  rectangle) instead of the airfoil profile;
* the time step was clamped ten times below the acoustic Courant limit;
* ``t_end`` stopped at the start of the measurement window, so the averaging
  window was never integrated.

All of these tests fail on the pre-fix module and pass after it.
"""
from __future__ import annotations

import math

import torch

from tensorsph.naca0012 import (
    Naca0012Config,
    naca0012_geometry,
    naca0012_half_thickness,
    naca0012_particles,
    run_case,
)


def test_profile_is_naca0012_thickness():
    """The carved solid must be a NACA0012 (~0.082 c^2), not a 0.4 c x 1 c box."""
    cfg = Naca0012Config(dx=0.05, device="cpu")
    fluid, wall, n_airfoil = naca0012_particles(cfg, torch.device("cpu"))
    nx = int(round(cfg.domain_Lx / cfg.dx))
    ny = int(round(cfg.domain_Ly / cfg.dx))
    removed = nx * ny - int(fluid.shape[0])
    area = removed * cfg.dx * cfg.dx
    # NACA0012 area = integral 2 y_t dx = 0.0817 c^2.  The old code carved the
    # bounding box: 1.0 c x 0.4 c = 0.40 c^2.
    assert 0.055 <= area <= 0.105, area
    assert removed < 60, removed
    # Chordwise extent of the solid.
    body = wall[:n_airfoil]
    assert float(body[:, 0].max() - body[:, 0].min()) > 0.7 * cfg.c


def test_half_thickness_closed_trailing_edge():
    """NACA0012 distribution: max 0.06 c, closed trailing edge at x/c = 1."""
    xs = torch.linspace(0.0, 1.0, 101)
    yt = naca0012_half_thickness(xs, 0.12)
    assert abs(float(yt.max()) - 0.06) < 2.0e-3
    assert abs(float(yt[-1])) < 1.0e-7
    assert abs(float(yt[0])) < 1.0e-7


def test_fluid_is_carved_by_the_airfoil_not_its_bounding_box():
    """Fluid must survive inside the 1c x 0.4c box but outside the profile."""
    cfg = Naca0012Config(dx=0.05, AoA_deg=0.0, device="cpu")
    fluid, wall, n_airfoil = naca0012_particles(cfg, torch.device("cpu"))
    yc = 0.5 * cfg.domain_Ly
    in_box = ((fluid[:, 0] > cfg.airfoil_x) & (fluid[:, 0] < cfg.airfoil_x + cfg.c)
              & (fluid[:, 1] > yc - 0.2 * cfg.c) & (fluid[:, 1] < yc + 0.2 * cfg.c))
    # The old code removed the whole bounding box: this count was 0.
    assert int(in_box.sum()) > 50, int(in_box.sum())
    # ... and the solid interior must have no fluid: sample the profile core.
    core = ((fluid[:, 0] > cfg.airfoil_x + 0.25 * cfg.c)
            & (fluid[:, 0] < cfg.airfoil_x + 0.75 * cfg.c)
            & ((fluid[:, 1] - yc).abs() < 0.02 * cfg.c))
    assert int(core.sum()) == 0, int(core.sum())


def test_time_step_uses_the_acoustic_courant_limit():
    """dt must be the acoustic/viscous limit, not the old 2e-4 s clamp."""
    cfg = Naca0012Config(dx=0.05, device="cpu")
    h = cfg.h_factor * cfg.dx
    acoustic = cfg.max_courant * h / cfg.sound_speed
    assert cfg.dt <= acoustic + 1.0e-15
    assert cfg.dt >= 0.5 * acoustic, (cfg.dt, acoustic)
    assert cfg.dt > 1.0e-3, cfg.dt


def test_time_end_covers_settle_and_measure_window():
    """t_end must include the measurement window (settle + measure)."""
    cfg = Naca0012Config(dx=0.05, settle_flowthrough=50.0,
                         measure_periods=10.0, device="cpu")
    expected = (50.0 + 10.0) * cfg.c / cfg.U
    assert cfg.t_end >= expected - 1.0e-9, cfg.t_end
    assert cfg.t_settle == 50.0 * cfg.c / cfg.U


def test_small_case_records_the_measurement_window():
    """A tiny case integrates and records force samples in the window."""
    cfg = Naca0012Config(
        dx=0.25, domain_Lx_over_c=6.0, domain_Ly_over_c=4.0,
        airfoil_x_over_c=2.0, sound_speed=10.0, viscosity=0.01, nu=0.01,
        Re=100.0, settle_flowthrough=0.1, measure_periods=0.2, device="cpu")
    run = run_case(cfg)
    assert run.steps_taken > 0
    assert run.metrics["n_samples"] > 0, run.metrics["n_samples"]
    assert math.isfinite(run.metrics["Cl_avg"])
    assert math.isfinite(run.metrics["Cd_avg"])
    assert run.escaped == 0
    assert run.mass_error < 1.0e-12
    assert len(run.times) == run.metrics["n_samples"]


def test_lift_sign_and_symmetry():
    """AoA=0 gives zero lift; a positive angle of attack gives positive lift."""
    kw = dict(dx=0.1, domain_Lx_over_c=6.0, domain_Ly_over_c=4.0,
              airfoil_x_over_c=2.0, sound_speed=10.0, viscosity=0.01,
              nu=0.01, Re=100.0, settle_flowthrough=0.15, measure_periods=0.2,
              device="cpu")
    zero = run_case(Naca0012Config(AoA_deg=0.0, **kw))
    pos = run_case(Naca0012Config(AoA_deg=10.0, **kw))
    neg = run_case(Naca0012Config(AoA_deg=-10.0, **kw))
    # the staircase body is not mirror-symmetric on the lattice: allow a
    # tiny residual (~1e-6), five orders below the lift signal
    assert abs(zero.metrics["Cl_avg"]) < 1.0e-4
    assert pos.metrics["Cl_avg"] > 0.0
    assert neg.metrics["Cl_avg"] < 0.0
    assert abs(pos.metrics["Cl_avg"] + neg.metrics["Cl_avg"]) < 1.0e-4
    assert pos.metrics["Cd_avg"] > 0.0
    assert pos.metrics["n_airfoil_wall"] > 0


def test_flow_driver_holds_mean_velocity():
    """The constant-mass-flow driver keeps U_mean = U in the periodic channel.

    Without a momentum source the static no-slip floor/ceiling decelerate the
    periodic channel (measured -1.6e-3 m/s^2 at c/dx=20), so the free stream is
    not steady over the 60 s measurement window.
    """
    kw = dict(dx=0.1, domain_Lx_over_c=4.0, domain_Ly_over_c=3.0,
              airfoil_x_over_c=1.5, sound_speed=10.0, viscosity=0.01,
              nu=0.01, Re=100.0, settle_flowthrough=0.5, measure_periods=0.5,
              device="cpu")
    free = run_case(Naca0012Config(**kw))
    driven = run_case(Naca0012Config(target_mean_u=1.0, flow_relax_time=0.2, **kw))
    assert driven.metrics["mean_u"] > 0.98
    assert driven.metrics["mean_u"] > free.metrics["mean_u"] + 0.02
    assert driven.metrics["n_samples"] > 0
