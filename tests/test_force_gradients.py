"""Gradients of the force map through the zero cut-off of the pressures.

The acceleration is the map every sensitivity of a WCSPH run starts from, and
its pressures are cut off at zero.  With the classic hard cut-off the map has
no derivative for a particle sitting on the cut, and a central difference of
anything computed from the acceleration is wrong for every component that
moves such a particle across it.  Here reverse-mode autograd is compared with
a central difference through one force evaluation, through five steps, through
a static wall, and with respect to the smoothing length, the artificial
viscosity and the viscosity.  The negative controls show the same comparisons
failing with ``pressure_cut_width = 0``.
"""
from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from gradcheck_kit import autograd_of, check_gradient, fd_sweep, format_sweep, rel_error
from tensorsph.wcsph import kernels
from tensorsph.wcsph import solver as solver_module
from tensorsph.wcsph.cases import box_walls, lattice_box
from tensorsph.wcsph.solver import Solver, WCSPHConfig, pressure_cut

DX, G = 0.01, 9.81
STEPS = (1.0e-6, 1.0e-7, 1.0e-8)
TOL = 1.0e-6
F64 = {"dtype": torch.float64}
WIDTH = WCSPHConfig().pressure_cut_width


def config(**overrides) -> WCSPHConfig:
    """A free blob by default: no wall, no gravity, no dissipation, masses as given."""
    settings = dict(dim=2, dx=DX, h_factor=1.3, kernel="quintic", rho0=1000.0, c0=25.0,
                    gamma=7.0, alpha_av=0.0, beta_av=0.0, viscosity=0.0, gravity=0.0,
                    boundary="none", density_calibration=False)
    settings.update(overrides)
    return WCSPHConfig(**settings)


def classic_tait(rho: torch.Tensor, cfg: WCSPHConfig) -> torch.Tensor:
    """The Tait law with the hard cut-off, independent of the module's cut."""
    ratio = (rho / cfg.rho0).clamp_min(0.0)
    return (cfg.bulk_modulus * (ratio.pow(cfg.gamma) - 1.0)).clamp_min(0.0)


def rounded_tait(rho: torch.Tensor, cfg: WCSPHConfig) -> torch.Tensor:
    """The module's law at the default width, independent of the module's cut."""
    ratio = (rho / cfg.rho0).clamp_min(0.0)
    return pressure_cut(cfg.bulk_modulus * (ratio.pow(cfg.gamma) - 1.0),
                        WIDTH * cfg.bulk_modulus)


def acceleration(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor, mass: torch.Tensor,
                 wall: torch.Tensor | None = None, h: torch.Tensor | None = None) -> torch.Tensor:
    solver = Solver(cfg, pos, vel, mass, wall_pos=wall)
    if h is not None:
        solver.state.h = h * torch.ones(pos.shape[0], **F64)
    return solver.force(0.0)


def tait_ratio(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor,
               mass: torch.Tensor) -> torch.Tensor:
    """``(rho/rho0)^gamma - 1`` of every particle: zero where the cut-off has its corner."""
    solver = Solver(cfg, pos, vel, mass)
    solver.force(0.0)
    return (solver.state.rho / cfg.rho0).pow(cfg.gamma) - 1.0


def blob(n: int = 14):
    """A square drop with a compressed core and a swirling velocity field."""
    xs = torch.linspace(0.0, (n - 1) * DX, n, **F64)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    pos = torch.stack((gx.ravel(), gy.ravel()), 1)
    vel = torch.stack((0.02 * torch.sin(gx.ravel() * 400.0) * torch.cos(gy.ravel() * 300.0),
                       0.02 * torch.cos(gx.ravel() * 250.0) * torch.sin(gy.ravel() * 350.0)), 1)
    centre = (n - 1) * DX / 2
    excess = 0.08 * torch.exp(-((gx - centre) ** 2 + (gy - centre) ** 2) / (2.0 * 0.01 ** 2))
    return pos, vel, (1000.0 * DX ** 2 * (1.0 + excess)).ravel()


def blob_with_a_particle_on_the_corner():
    """The blob with one particle's mass tuned so that its pressure sits on the corner.

    The candidate is the particle with the largest acceleration among those whose
    pressure is within ``2e-3`` of the corner; its mass is corrected with Newton
    steps on the density it computes for itself, which is linear in that mass.
    """
    pos, vel, mass = blob()
    classic = config(pressure_cut_width=0.0)
    with torch.no_grad():
        acc = acceleration(classic, pos, vel, mass)
        q = tait_ratio(classic, pos, vel, mass)
        near = [i for i in range(q.numel()) if abs(float(q[i])) < 2.0e-3]
        assert near, "no particle of the blob near the corner"
        corner = max(near, key=lambda i: float(acc[i].abs().max()))
        for _ in range(3):
            solver = Solver(classic, pos, vel, mass)
            solver.force(0.0)
            w0 = kernels.self_contribution(solver.state.h, classic.dim, classic.kernel)
            mass[corner] -= (solver.state.rho[corner] - classic.rho0) / w0[corner]
        q = tait_ratio(classic, pos, vel, mass)
    assert abs(float(q[corner])) < 1.0e-9, f"particle {corner} is at {float(q[corner]):.3e}"
    return pos, vel, mass


def kinetic_energy_after(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor,
                         mass: torch.Tensor, steps: int = 5, dt: float = 2.0e-5) -> torch.Tensor:
    solver = Solver(cfg, pos, vel, mass)
    for _ in range(steps):
        solver.step(dt=dt)
    return 0.5 * (solver.state.mass * solver.state.vel.square().sum(dim=1)).sum()


def power_of_the_force(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor,
                       mass: torch.Tensor) -> torch.Tensor:
    """``sum_i m_i v_i . a_i``: linear in the two dissipation coefficients."""
    return (mass * (vel * acceleration(cfg, pos, vel, mass)).sum(dim=1)).sum()


def squared_norm(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor, mass: torch.Tensor,
                 wall: torch.Tensor | None = None, subset: list[int] | None = None):
    def objective(p: torch.Tensor) -> torch.Tensor:
        acc = acceleration(cfg, p, vel, mass, wall=wall)
        return (acc if subset is None else acc[subset]).square().sum()

    return objective


# --------------------------------------------------------------------------- #
# one force evaluation
# --------------------------------------------------------------------------- #
def test_positions_gradient_through_the_pressure_cut() -> None:
    pos, vel, mass = blob()
    cfg = config()
    with torch.no_grad():
        q = tait_ratio(cfg, pos, vel, mass)
    assert int((q.abs() < WIDTH).sum()) >= 4, "no particle in the band of the corner"
    assert int((q < -10.0 * WIDTH).sum()) >= 40, "no particle on the free surface"
    sweep = check_gradient(squared_norm(cfg, pos, vel, mass), pos, tol=TOL, steps=STEPS,
                           name="dJ/dpos")
    assert max(sweep.values()) < TOL, format_sweep(sweep)


def test_classic_cut_fails_the_positions_gradient_at_step_1e_6() -> None:
    """Negative control: the same difference with the hard cut-off, same state."""
    pos, vel, mass = blob()
    cfg = config(pressure_cut_width=0.0)
    objective = squared_norm(cfg, pos, vel, mass)
    sweep = fd_sweep(objective, pos, autograd_of(objective, pos), steps=(1.0e-6,))
    assert sweep[1.0e-6] > 1.0e-3, format_sweep(sweep)


def test_particle_on_the_corner_classic_cut() -> None:
    """Negative control: a particle sitting on the corner of the hard cut-off makes the
    central difference wrong at every step, and no smaller step repairs it."""
    pos, vel, mass = blob_with_a_particle_on_the_corner()
    cfg = config(pressure_cut_width=0.0)
    objective = squared_norm(cfg, pos, vel, mass)
    sweep = fd_sweep(objective, pos, autograd_of(objective, pos), steps=STEPS)
    assert min(sweep.values()) > 1.0e-3, format_sweep(sweep)


def test_particle_on_the_corner_rounded_cut() -> None:
    pos, vel, mass = blob_with_a_particle_on_the_corner()
    cfg = config()
    sweep = check_gradient(squared_norm(cfg, pos, vel, mass), pos, tol=TOL, steps=STEPS,
                           name="dJ/dpos at the corner")
    assert max(sweep.values()) < TOL, format_sweep(sweep)


def test_force_outside_the_band_is_unchanged() -> None:
    """The price of the rounded corner: nothing measurable above the band."""
    pos, vel, mass = blob()
    with torch.no_grad():
        rounded = acceleration(config(), pos, vel, mass)
        classic = acceleration(config(pressure_cut_width=0.0), pos, vel, mass)
        q = tait_ratio(config(), pos, vel, mass)
    above_band = q > 3.7 * WIDTH
    assert int(above_band.sum()) >= 40
    own = ((rounded - classic).abs().amax(dim=1)
           / classic.abs().amax(dim=1).clamp_min(1.0e-12))
    assert float(own[above_band].max()) < 0.01
    assert rel_error(classic, rounded) < 1.0e-3


# --------------------------------------------------------------------------- #
# scalars
# --------------------------------------------------------------------------- #
def test_smoothing_length_gradient() -> None:
    pos, vel, mass = blob()
    cfg = config()
    h = torch.tensor(1.3 * DX, **F64)
    objective = lambda value: acceleration(cfg, pos, vel, mass, h=value).square().sum()  # noqa: E731
    sweep = check_gradient(objective, h, tol=TOL, steps=STEPS, name="dJ/dh")
    assert sweep[1.0e-7] < TOL, format_sweep(sweep)


@pytest.mark.parametrize("name, field, value", [("alpha", "alpha_av", 0.1),
                                                ("nu", "viscosity", 1.0e-3)])
def test_dissipation_coefficient_gradient(name: str, field: str, value: float) -> None:
    """The work done by the force is linear in both coefficients, so the central
    difference has no truncation error and must agree to rounding."""
    pos, vel, mass = blob()
    cfg = config()
    parameter = torch.tensor(value, **F64)

    def objective(v: torch.Tensor) -> torch.Tensor:
        return power_of_the_force(dataclasses.replace(cfg, **{field: v}), pos, vel, mass)

    sweep = check_gradient(objective, parameter, tol=1.0e-8, name=f"dP/d{name}")
    assert sweep[1.0e-7] < TOL, format_sweep(sweep)


# --------------------------------------------------------------------------- #
# five steps
# --------------------------------------------------------------------------- #
def test_positions_gradient_through_five_steps() -> None:
    pos, vel, mass = blob(10)
    cfg = config(alpha_av=0.1)
    sweep = check_gradient(lambda p: kinetic_energy_after(cfg, p, vel, mass), pos, tol=TOL,
                           steps=STEPS, name="dKE/dpos")
    assert max(sweep.values()) < TOL, format_sweep(sweep)


def test_artificial_viscosity_gradient_through_five_steps() -> None:
    pos, vel, mass = blob(10)
    cfg = config(alpha_av=0.1)
    alpha = torch.tensor(0.1, **F64)

    def objective(value: torch.Tensor) -> torch.Tensor:
        changed = dataclasses.replace(cfg, alpha_av=value)
        return kinetic_energy_after(changed, pos, vel, mass)

    sweep = check_gradient(objective, alpha, tol=TOL, steps=STEPS, name="dKE/dalpha")
    assert sweep[1.0e-7] < TOL, format_sweep(sweep)


# --------------------------------------------------------------------------- #
# static wall
# --------------------------------------------------------------------------- #
COLS, ROWS = 10, 4
LOWER, UPPER = (0.0, 0.0), (COLS * DX, ROWS * DX)
NEAR_THE_TOP = [iy * COLS + ix for iy in (2, 3) for ix in (0, 1, 2)]


def open_tank():
    """The fleet's tank without its lid: fluid 10 x 4, three wall layers, the wall
    rows up to one spacing above the surface.  Returns the index of the left-wall
    particle level with the surface, the contact line."""
    pos = lattice_box(LOWER, UPPER, DX, 2)
    wall = box_walls(LOWER, UPPER, DX, 2, layers=3)
    wall = wall[wall[:, 1] <= UPPER[1] + DX + 1.0e-6]
    at_the_surface = (wall[:, 0] < -0.6 * DX) & ((wall[:, 1] - UPPER[1]).abs() < 1.0e-6)
    return pos, torch.zeros_like(pos), wall, int(torch.nonzero(at_the_surface).ravel()[0])


def tank_mass(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor,
              wall: torch.Tensor) -> torch.Tensor:
    """Masses as the fleet's dam-break builder makes them: calibrated, then hydrostatic."""
    with torch.no_grad():
        solver = Solver(dataclasses.replace(cfg, density_calibration=True), pos, vel,
                        torch.full((pos.shape[0],), cfg.rho0 * DX ** 2, **F64), wall_pos=wall)
        solver.apply_hydrostatic_mass(UPPER[1])
        return solver.state.mass.clone()


def uncut_wall_pressure(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor,
                        mass: torch.Tensor, wall: torch.Tensor, law) -> torch.Tensor:
    """The Adami wall extrapolation before its cut-off, the fluid pressures from ``law``."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(solver_module, "tait_pressure", law)
        patch.setattr(solver_module, "pressure_cut", lambda pressure, width: pressure)
        solver = Solver(cfg, pos, vel, mass, wall_pos=wall)
        solver.force(0.0)
    return solver.state.wall_pressure.clone()


def contact_line(cfg: WCSPHConfig, pos: torch.Tensor, vel: torch.Tensor, wall0: torch.Tensor,
                 contact: int, law):
    """The wall lattice shifted vertically until the contact-line wall particle sits on
    the corner of the wall-pressure cut-off: its uncut pressure, the fluid pressures
    taken from ``law``, changes sign across the shift."""
    with torch.no_grad():
        def state(shift: float):
            wall = wall0 + torch.tensor([0.0, shift * DX], **F64)
            mass = tank_mass(cfg, pos, vel, wall)
            raw = float(uncut_wall_pressure(cfg, pos, vel, mass, wall, law)[contact])
            return raw, wall, mass

        lo, hi = -0.5, 0.5
        p_lo = state(lo)[0]
        p_hi = state(hi)[0]
        assert p_lo * p_hi < 0.0, "a shift of half a spacing does not bracket the corner"
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            p_mid, wall, mass = state(mid)
            if p_mid * p_lo > 0.0:
                lo, p_lo = mid, p_mid
            else:
                hi = mid
        residual, wall, mass = state(0.5 * (lo + hi))
    assert abs(residual) < 1.0e-6, f"contact line not reached: {residual:.3e} Pa"
    return wall, mass


def test_positions_gradient_in_a_tank_with_a_wall() -> None:
    pos, vel, wall0, _ = open_tank()
    cfg = config(gravity=G, boundary="dynamic", alpha_av=0.1)
    mass = tank_mass(cfg, pos, vel, wall0)
    sweep = check_gradient(squared_norm(cfg, pos, vel, mass, wall0), pos, tol=TOL, steps=STEPS,
                           name="dJ/dpos in a tank")
    assert max(sweep.values()) < TOL, format_sweep(sweep)


def test_wall_particle_on_the_corner_has_a_pressure_and_a_gradient() -> None:
    """A wall particle level with the free surface has an extrapolated pressure at the
    corner of the wall cut-off.  Rounded, it carries ``eps B ln 2`` and the gradient of
    the fluid next to it agrees with the central difference."""
    pos, vel, wall0, contact = open_tank()
    cfg = config(gravity=G, boundary="dynamic", alpha_av=0.1)
    wall, mass = contact_line(cfg, pos, vel, wall0, contact, rounded_tait)
    solver = Solver(cfg, pos, vel, mass, wall_pos=wall)
    solver.force(0.0)
    assert float(solver.state.wall_pressure[contact]) == pytest.approx(
        cfg.bulk_modulus * WIDTH * math.log(2.0), abs=1.0e-6)
    objective = squared_norm(cfg, pos, vel, mass, wall, NEAR_THE_TOP)
    sweep = check_gradient(objective, pos, tol=TOL, steps=STEPS, name="contact line")
    assert max(sweep.values()) < TOL, format_sweep(sweep)


def test_hard_cut_is_the_previous_wall_pressure() -> None:
    """``pressure_cut_width = 0`` leaves the wall pressure bit for bit what it was:
    the Adami extrapolation of the classic pressures, clamped at zero, on both
    sides of the clamp."""
    pos, vel, wall0, _ = open_tank()
    cfg = config(gravity=G, boundary="dynamic", alpha_av=0.1, pressure_cut_width=0.0)
    mass = tank_mass(cfg, pos, vel, wall0)
    raw = uncut_wall_pressure(dataclasses.replace(cfg, pressure_cut_width=WIDTH),
                              pos, vel, mass, wall0, classic_tait)
    assert bool((raw > 0.0).any()) and bool((raw < 0.0).any())
    solver = Solver(cfg, pos, vel, mass, wall_pos=wall0)
    solver.force(0.0)
    torch.testing.assert_close(solver.state.wall_pressure, raw.clamp_min(0.0), rtol=0.0, atol=0.0)


def test_wall_particle_on_the_corner_classic_cut() -> None:
    """Negative control: with the hard cut-off the contact line has no gradient."""
    pos, vel, wall0, contact = open_tank()
    cfg = config(gravity=G, boundary="dynamic", alpha_av=0.1, pressure_cut_width=0.0)
    wall, mass = contact_line(cfg, pos, vel, wall0, contact, classic_tait)
    objective = squared_norm(cfg, pos, vel, mass, wall, NEAR_THE_TOP)
    sweep = fd_sweep(objective, pos, autograd_of(objective, pos), steps=STEPS)
    assert min(sweep.values()) > 1.0e-5, format_sweep(sweep)


def test_it_is_the_wall_cut_that_matters_at_the_contact_line(monkeypatch) -> None:
    """Rounding the Tait cut alone leaves the contact line without a gradient; rounding
    the wall cut alone restores it.  One width serves both."""
    pos, vel, wall0, contact = open_tank()
    rounded = config(gravity=G, boundary="dynamic", alpha_av=0.1)
    hard = dataclasses.replace(rounded, pressure_cut_width=0.0)

    monkeypatch.setattr(solver_module, "tait_pressure", rounded_tait)
    wall, mass = contact_line(rounded, pos, vel, wall0, contact, rounded_tait)
    objective = squared_norm(hard, pos, vel, mass, wall, NEAR_THE_TOP)
    sweep = fd_sweep(objective, pos, autograd_of(objective, pos), steps=STEPS)
    assert min(sweep.values()) > 1.0e-5, "Tait cut rounded, wall cut hard: " + format_sweep(sweep)

    monkeypatch.setattr(solver_module, "tait_pressure", classic_tait)
    wall, mass = contact_line(rounded, pos, vel, wall0, contact, classic_tait)
    objective = squared_norm(rounded, pos, vel, mass, wall, NEAR_THE_TOP)
    sweep = check_gradient(objective, pos, tol=TOL, steps=STEPS, name="wall cut rounded")
    assert max(sweep.values()) < TOL, "Tait cut hard, wall cut rounded: " + format_sweep(sweep)
