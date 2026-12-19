"""Three-dimensional Taylor-Green vortex in a triply periodic cube.

Why this module exists
----------------------
The 3-D branch of this repository (``tensorsph.threed``) could compute a
triply periodic *linear* decay -- the double-shear wave of
:func:`tensorsph.threed.solver.run_shear_wave`, whose convective term
vanishes identically -- but it had no case whose velocity field varies in all
three directions *and* carries a non-zero convective term.  The Taylor-Green
vortex is exactly that case:

    u0 = ( sin x cos y cos z,  -cos x sin y cos z,  0 )   on [0, 2 pi)^3.

It is divergence free (``d_x u + d_y v + d_z w = cos x cos y cos z -
cos x cos y cos z = 0``), it is genuinely three-dimensional, and it has no wall
and no free surface, so the total linear momentum must stay at round-off.

What the reference is, exactly
------------------------------
The reference used by the benchmark is the **linearised (leading-order)**
solution

    u(x, t) = u0(x) exp(-3 nu t),

because the Laplacian of the (1,1,1) mode is ``-(1^2 + 1^2 + 1^2) u0 = -3 u0``.
This is the classical Taylor & Green (1937) statement for the three-dimensional
vortex, and it is the reference the CFD/SPH verification literature uses for a
decay-rate check.

The honest caveat, which the benchmark keeps visible instead of hiding: in
**three** dimensions the convective term is *not* a pure gradient, so
``exp(-3 nu t)`` is the leading-order solution of the full Navier-Stokes
equations, not an exact one.  The non-gradient remainder of
``(u . grad) u`` is what makes the true decay rate drift away from ``3 nu``
at finite Reynolds number.  The companion benchmark
``benchmarks/SPH-TAYLOR-GREEN-3D/spectral_reference.py`` therefore solves the
same initial-value problem with an independent pseudo-spectral code, so the
report can separate the two error sources:

* ``|3 nu - rate_spectral| / 3 nu``  -- physics (nonlinear) correction,
* ``|rate_sph - rate_spectral| / 3 nu`` -- discretisation error of the solver.

The measurement
---------------
Two independent amplitude measures are recorded, both of which decay exactly as
``exp(-3 nu t)`` for the reference solution:

``rms_fluctuation``
    ``sqrt(<|u - <u|>^2>)``.  For the reference field ``<u> = 0`` and
    ``rms(0) = 1/2`` exactly (the two non-zero components each carry a mean
    square of 1/8).  Removing the mean makes the measure insensitive to the
    spurious uniform drift an SPH scheme can inject.

``mode_amplitude``
    the least-squares projection of ``u_x`` onto the shape
    ``sin x cos y cos z``: ``<u_x shape> / <shape^2>``.  Because the shape
    equals 1 at the velocity antinode ``(pi/2, 0, 0)``, this projection *is*
    the value of ``u`` at the antinode for the exact solution, i.e. the second
    reference quantity of the case.

The decay rate is the least-squares slope of ``ln a`` against ``t`` (the
``t = 0`` sample is dropped, exactly as in
:func:`tensorsph.threed.solver.fit_decay_rate`).

References
----------
    Taylor, G. I. and Green, A. A. (1937), "On the decay of the vortices in a
    viscous fluid", Proc. R. Soc. Lond. A 157, 336-353.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from ..registry import capability
from .conservation import diagnostics
from .kernel3 import calibrated_particle_mass
from .neighbors3 import minimum_image, periodic_pairs
from .operators3 import accelerations, viscous_acceleration
from .solver import acoustic_dt, cubic_lattice, fit_decay_rate

__all__ = [
    "TGV3DResult",
    "run_taylor_green_3d",
    "taylor_green_decay_rate",
    "taylor_green_shape",
    "taylor_green_velocity",
]


def taylor_green_velocity(pos: torch.Tensor) -> torch.Tensor:
    """Initial velocity of the 3-D Taylor-Green vortex.

    ``u = sin x cos y cos z``, ``v = -cos x sin y cos z``, ``w = 0``.
    """
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    vel = torch.zeros_like(pos)
    vel[:, 0] = torch.sin(x) * torch.cos(y) * torch.cos(z)
    vel[:, 1] = -torch.cos(x) * torch.sin(y) * torch.cos(z)
    return vel


def taylor_green_shape(pos: torch.Tensor) -> torch.Tensor:
    """Shape of the (1,1,1) mode: ``sin x cos y cos z`` (equals 1 at the antinode)."""
    return (torch.sin(pos[:, 0]) * torch.cos(pos[:, 1]) * torch.cos(pos[:, 2]))


def taylor_green_decay_rate(nu: float) -> float:
    """``3 nu``: the Laplacian eigenvalue of the (1,1,1) mode is ``-3``."""
    return 3.0 * float(nu)


def rms_fluctuation(vel: torch.Tensor) -> float:
    """``sqrt(<|u - <u>|^2>)`` -- the primary amplitude measure."""
    fluctuation = vel - vel.mean(dim=0)
    return float(torch.sqrt((fluctuation * fluctuation).sum(dim=1).mean()))


def mode_amplitude(pos: torch.Tensor, vel: torch.Tensor) -> float:
    """Least-squares projection of ``u_x`` onto ``sin x cos y cos z``.

    Equals the value of ``u`` at the velocity antinode ``(pi/2, 0, 0)`` for
    the exact solution, and ``1.0`` at ``t = 0``.
    """
    shape = taylor_green_shape(pos)
    numerator = float((vel[:, 0] * shape).mean())
    denominator = float((shape * shape).mean())
    if denominator <= 0.0:
        return float("nan")
    return numerator / denominator


@dataclass
class TGV3DResult:
    """Outcome of one 3-D Taylor-Green run."""

    n: int
    dx: float
    h: float
    nu: float
    wavenumber: float
    sound_speed: float
    rho0: float
    t_end: float
    dt: float
    steps: int
    renormalise: bool
    viscous_order: int = 2
    courant: float = 0.25
    incompressible_density: bool = False
    advect_particles: bool = True
    times: list = field(default_factory=list)
    amplitudes: list = field(default_factory=list)
    mode_amplitudes: list = field(default_factory=list)
    fit_rate: float = float("nan")
    fit_rate_mode: float = float("nan")
    analytic_rate: float = float("nan")
    diagnostics: list = field(default_factory=list)
    pairs_last: int = 0
    pair_rebuilds: int = 0
    momentum_scale: float = 0.0
    snapshot: dict = field(default_factory=dict)

    @property
    def rate_error(self) -> float:
        """Relative error of the fitted rate against the linearised reference.

        ``nan`` when the reference rate is zero (the ``nu = 0`` control): a
        relative error against zero is not a number, and pretending otherwise
        would hide the very quantity the control is meant to expose.
        """
        if self.analytic_rate == 0.0:
            return float("nan")
        return (self.fit_rate - self.analytic_rate) / self.analytic_rate

    def as_dict(self) -> dict:
        first = self.diagnostics[0]
        last = self.diagnostics[-1]
        amplitude0 = self.amplitudes[0] if self.amplitudes else float("nan")
        return {
            "case": "taylor_green_3d",
            "n": self.n,
            "particles": self.n ** 3,
            "dx": self.dx,
            "h": self.h,
            "h_over_dx": self.h / self.dx,
            "kh": self.wavenumber * self.h,
            "nu": self.nu,
            "wavenumber": self.wavenumber,
            "sound_speed": self.sound_speed,
            "rho0": self.rho0,
            "t_end": self.t_end,
            "dt": self.dt,
            "steps": self.steps,
            "courant": self.courant,
            "renormalise_viscous_operator": self.renormalise,
            "viscous_operator_order": self.viscous_order,
            "incompressible_density": self.incompressible_density,
            "advect_particles": self.advect_particles,
            "amplitude0_rms": amplitude0,
            "mach": (amplitude0 / self.sound_speed) if amplitude0 else None,
            "decay": {
                "fit_rate": self.fit_rate,
                "fit_rate_mode_projection": self.fit_rate_mode,
                "analytic_rate": self.analytic_rate,
                "rel_error": self.rate_error,
                "amplitude_final": self.amplitudes[-1] if self.amplitudes else None,
                "amplitude_ratio_final_over_initial": (
                    self.amplitudes[-1] / amplitude0
                    if self.amplitudes and amplitude0 else None),
                "mode_amplitude_final": (self.mode_amplitudes[-1]
                                         if self.mode_amplitudes else None),
            },
            "conservation": {
                "momentum_scale_sum_m_abs_v": self.momentum_scale,
                "momentum_final_over_scale": (
                    last["momentum_magnitude"] / self.momentum_scale
                    if self.momentum_scale > 0.0 else None),
                "mass_relative_drift": (last["mass"] - first["mass"]) / first["mass"],
                "momentum_initial": first["momentum"],
                "momentum_final": last["momentum"],
                "momentum_magnitude_initial": first["momentum_magnitude"],
                "momentum_magnitude_final": last["momentum_magnitude"],
                "momentum_magnitude_peak": max(d["momentum_magnitude"]
                                               for d in self.diagnostics),
                "kinetic_energy_initial": first["kinetic_energy"],
                "kinetic_energy_final": last["kinetic_energy"],
                "total_energy_initial": first["total_energy"],
                "total_energy_final": last["total_energy"],
                "total_energy_relative_drift": (
                    (last["total_energy"] - first["total_energy"])
                    / first["total_energy"]),
                "angular_momentum_drift": [
                    b - a for a, b in zip(first["angular_momentum"],
                                          last["angular_momentum"])],
            },
            "pairs_last": self.pairs_last,
            "pair_rebuilds": self.pair_rebuilds,
            "snapshot": self.snapshot,
            "series": {
                "times": self.times,
                "amplitudes": self.amplitudes,
                "mode_amplitudes": self.mode_amplitudes,
            },
        }


@capability(
    id="sph.case.taylor_green_3d",
    kind="solver",
    maturity="developing",
    wired=True,
    tested=True,
    verified=False,
    test_path="tests/test_threed_taylor_green.py",
    evidence={
        "grade": "XVALUE",
        "note": "3-D Taylor-Green vortex in a triply periodic cube: the decay "
                "rate of the (1,1,1) mode is measured against 3 nu (Taylor & "
                "Green 1937).  The committed benchmark "
                "(benchmarks/SPH-TAYLOR-GREEN-3D/verdict.json) currently "
                "default WCSPH path FAILS the 5 % tolerance because Lagrangian "
                "density noise becomes a spurious pressure gradient.  The opt-in "
                "linearised incompressible SPH path (fixed periodic lattice, "
                "fourth-order viscous operator) is exercised by "
                "benchmarks/SPH-TAYLOR-GREEN-3D/verdict-step5.json.  The reference "
                "is independently checked by a numpy-only pseudo-spectral "
                "Navier-Stokes solver (spectral_reference.json).",
    },
)
def run_taylor_green_3d(*, n: int = 16, box: float = 2.0 * math.pi,
                        h_factor: float = 1.3, nu: float = 0.01,
                        sound_speed: float = 20.0, rho0: float = 1000.0,
                        gamma: float = 7.0, t_end: float = 1.0,
                        dt: float | None = None, steps: int | None = None,
                        sample_every: int = 10, skin_factor: float = 0.25,
                        renormalise: bool = True, viscous_order: int = 2,
                        courant: float = 0.25,
                        incompressible_density: bool = False,
                        advect_particles: bool = True,
                        dtype: torch.dtype = torch.float64) -> TGV3DResult:
    """Integrate the 3-D Taylor-Green vortex and fit its decay exponent.

    The particle cloud is a cubic lattice on the periodic box, the initial
    velocity is :func:`taylor_green_velocity`, and the right-hand side is the
    same 3-D WCSPH right-hand side used by the shear-wave case: summation
    density, Tait pressure, SPH pressure gradient and a (second-moment
    renormalised) viscous Laplacian, with no wall and no free surface.

    Parameters
    ----------
    n
        number of particles per direction (the lattice tiles the box exactly).
    box
        edge length of the periodic cube; the default ``2 pi`` puts one
        wavelength of the ``(1,1,1)`` mode in each direction, i.e. ``k = 1``.
    nu
        kinematic viscosity; the reference decay rate is ``3 nu``.
    incompressible_density
        opt-in linearised verification path.  When true, the density constraint
        is enforced exactly and only the conservative SPH viscous operator is
        evaluated; the default false keeps the historical WCSPH pressure path.
    advect_particles
        advance particle positions with the velocity.  The default true keeps
        the historical nonlinear run; the linearised kernel check sets it false
        so the periodic lattice and its operator moments remain fixed.
    """
    dx = box / n
    h = h_factor * dx
    wavenumber = 2.0 * math.pi / box          # one wavelength per edge
    rate = taylor_green_decay_rate(nu)
    if dt is None:
        dt = acoustic_dt(dx, h, sound_speed, courant=courant)
    if steps is None:
        steps = int(math.ceil(t_end / dt))
    viscous_limit = 0.125 * h * h / max(nu, 1.0e-30)
    if dt > viscous_limit:
        raise ValueError(
            f"dt = {dt:.3e} s exceeds the viscous limit 0.125 h^2/nu = "
            f"{viscous_limit:.3e} s")
    if wavenumber * h > 0.9:
        raise ValueError(
            f"k h = {wavenumber * h:.2f}: the kernel cannot represent this mode")
    if 2.0 * h >= 0.5 * box:
        raise ValueError(
            f"2 h = {2 * h:.3f} reaches half the box ({0.5 * box:.3f}): the "
            "minimum-image convention would break")

    pos = cubic_lattice((n, n, n), dx, dtype=dtype)
    mass = torch.full((pos.shape[0],),
                      calibrated_particle_mass(dx, h, rho0), dtype=dtype)
    vel = taylor_green_velocity(pos)

    cutoff = 2.0 * h * (1.0 + skin_factor)
    skin = cutoff - 2.0 * h
    pairs = periodic_pairs(pos, box, cutoff)
    reference = pos.clone()
    rebuilds = 1

    result = TGV3DResult(
        n=n, dx=dx, h=h, nu=nu, wavenumber=wavenumber, sound_speed=sound_speed,
        rho0=rho0, t_end=t_end, dt=dt, steps=steps, renormalise=renormalise,
        viscous_order=viscous_order, courant=courant,
        incompressible_density=incompressible_density,
        advect_particles=advect_particles,
        pairs_last=int(pairs.shape[0]), pair_rebuilds=rebuilds)

    def rhs(p, v):
        if incompressible_density:
            # Opt-in periodic verification path: enforce the incompressible
            # density constraint exactly and retain the conservative SPH
            # viscous operator.  The default WCSPH path below is unchanged.
            rho = torch.full_like(mass, rho0)
            acc = viscous_acceleration(
                p, v, mass, rho, nu, h, pairs, box=box,
                renormalise=renormalise, order=viscous_order)
            return acc, rho
        acc, rho, _ = accelerations(p, v, mass, h, pairs, rho0=rho0,
                                    sound_speed=sound_speed, gamma=gamma,
                                    viscosity=nu, box=box,
                                    renormalise=renormalise,
                                    viscous_order=viscous_order)
        return acc, rho

    # Scale of the momentum the flow could carry: the initial momentum is zero
    # by symmetry, so the honest denominator of a momentum drift is this scale.
    result.momentum_scale = float((mass.unsqueeze(-1) * vel.abs()).sum())

    acc, rho = rhs(pos, vel)
    times, amplitudes, modes, rows = [], [], [], []
    for k in range(steps + 1):
        if k % sample_every == 0:
            times.append(k * dt)
            amplitudes.append(rms_fluctuation(vel))
            modes.append(mode_amplitude(pos, vel))
            rows.append(diagnostics(pos, vel, mass, rho, rho0=rho0,
                                    sound_speed=sound_speed, gamma=gamma,
                                    periodic_box=box))
        if k == steps:
            # final state: a slab around y = 0 is kept so that the report can
            # show the velocity field next to the analytic solution.
            slab = pos[:, 1].abs() < 1.5 * dx
            result.snapshot = {
                "t": k * dt,
                "slab_half_width": float(1.5 * dx),
                "x": [float(v) for v in pos[slab, 0]],
                "y": [float(v) for v in pos[slab, 1]],
                "z": [float(v) for v in pos[slab, 2]],
                "u_x": [float(v) for v in vel[slab, 0]],
                "u_y": [float(v) for v in vel[slab, 1]],
                "u_z": [float(v) for v in vel[slab, 2]],
            }
            break
        # Kick-drift-kick; positions are wrapped so the periodic neighbour
        # search stays inside the box.
        vel = vel + 0.5 * dt * acc
        if advect_particles:
            pos = (pos + dt * vel).remainder(box)
            # ``pos`` is wrapped, so the displacement has to be taken modulo the
            # period; otherwise every boundary crossing looks like a jump of one
            # box length and forces a rebuild on every step.
            moved = torch.linalg.vector_norm(
                minimum_image(pos - reference, box), dim=1).max()
            if 2.0 * float(moved) > skin:
                pairs = periodic_pairs(pos, box, cutoff)
                reference = pos.clone()
                rebuilds += 1
        acc, rho = rhs(pos, vel)
        vel = vel + 0.5 * dt * acc

    result.times = times
    result.amplitudes = amplitudes
    result.mode_amplitudes = modes
    result.diagnostics = rows
    result.pairs_last = int(pairs.shape[0])
    result.pair_rebuilds = rebuilds
    result.analytic_rate = rate
    result.fit_rate = fit_decay_rate(times, amplitudes)
    result.fit_rate_mode = fit_decay_rate(times, modes)
    return result
