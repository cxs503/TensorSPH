"""1-D SPH for the linear acoustic wave reflection at a rigid wall.

Physics
-------
A 1-D linear acoustic wave (c0 = 20 m/s) in a tube (L = 1.0 m) with a rigid
wall at one end (x = L).  The wave reflects with amplitude preserved
(reflection coefficient R = 1), the wall pressure doubles (p_wall = 2 p_inc)
and the wall velocity vanishes (v_wall = 0).

For the Tait (barotropic) EOS

    p = B [(rho/rho0)^gamma - 1],   B = rho0 c0^2 / gamma

the linearised sound speed is ``c0 = sqrt(dp/drho)|_rho0`` exactly.

Numerics
--------
Lagrangian SPH on a 1-D lattice with a rigid wall at x = L:

* **density** -- summation form ``rho_i = sum_j m_j W(r_ij)`` over the
  extended particle set (fluid + wall ghosts).  Particle masses are
  Lagrangian: ``m_j = rho_j(0) * dx`` (set from the initial density field so
  that the summation reproduces the initial perturbation, not just rho0).
* **momentum** -- symmetric pressure form
  ``a_i = -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) dW_ij/dx``
* **EOS** -- Tait ``p = B[(rho/rho0)^gamma - 1]``
* **kernel** -- 1-D quintic B-spline (support ``3 h``)
* **time integration** -- second-order midpoint (RK2) with CFL step
* **rigid wall** -- mirror (ghost) particles at x = L: for each fluid particle
  within the kernel support of the wall, a ghost is placed at
  ``x_g = 2 L - x_i`` with ``v_g = -v_i``, ``rho_g = rho_i``, ``p_g = p_i``.
  Ghosts enter the density / momentum / continuity sums of every fluid
  particle inside their support (full cross-ghost coupling), which restores
  the partition of unity at the boundary and enforces v = 0 at the wall.

Measurement
-----------
* **reflection coefficient R** -- the ratio of the reflected-wave amplitude to
  the incident-wave amplitude, measured from the pressure field after the
  first reflection has returned to the source region.
* **wall pressure doubling** -- the ratio ``p_wall / p_inc`` at the wall,
  where ``p_inc`` is the incident pressure amplitude and ``p_wall`` is the
  peak pressure at the wall during the reflection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from ..wcsph.sod_shock import _quintic_w_1d, _quintic_dw_1d
from ..registry import capability

__all__ = [
    "WaveReflectionConfig",
    "run_wave_reflection",
    "measure_reflection_coefficient",
    "measure_wall_pressure_doubling",
    "tait_pressure",
    "linear_sound_speed",
]


@dataclass
class WaveReflectionConfig:
    """Configuration of the 1-D acoustic-wave-reflection SPH (SI units)."""

    #: number of fluid particles in the tube (0 < x < L)
    n_particles: int = 40
    #: tube length [m]
    L: float = 1.0
    #: reference density [kg/m^3]
    rho0: float = 1000.0
    #: EOS sound speed [m/s]
    c0: float = 20.0
    #: Tait exponent (water-like)
    gamma: float = 7.0
    #: Mach number of the perturbation (small-amplitude limit)
    Ma: float = 5e-4
    #: end time [s]
    t_end: float = 0.2
    #: smoothing length in units of the lattice spacing
    h_factor: float = 1.3
    #: CFL number for the acoustic step
    cfl: float = 0.2
    #: number of output snapshots (including t = 0)
    n_out: int = 41
    #: random seed
    seed: int = 0

    @property
    def dx(self) -> float:
        return self.L / self.n_particles

    @property
    def h(self) -> float:
        return self.h_factor * self.dx

    @property
    def k(self) -> float:
        return 2.0 * math.pi / self.L

    @property
    def omega(self) -> float:
        return self.c0 * self.k

    @property
    def period(self) -> float:
        return self.L / self.c0

    @property
    def bulk_modulus(self) -> float:
        return self.rho0 * self.c0**2 / self.gamma

    @property
    def support(self) -> float:
        return 3.0 * self.h

    @property
    def velocity_amplitude(self) -> float:
        return self.c0 * self.Ma

    @property
    def density_amplitude(self) -> float:
        return self.rho0 * self.Ma

    @property
    def pressure_amplitude(self) -> float:
        return self.rho0 * self.c0**2 * self.Ma

    def validate(self) -> None:
        if self.n_particles < 8:
            raise ValueError("n_particles must be >= 8")
        if self.L <= 0 or self.rho0 <= 0 or self.c0 <= 0 or self.gamma <= 0:
            raise ValueError("L, rho0, c0 and gamma must be positive")
        if not 0 < self.Ma < 0.05:
            raise ValueError("Ma must be in the small-amplitude limit (0, 0.05)")
        if self.t_end <= 0:
            raise ValueError("t_end must be positive")
        if self.h_factor <= 0 or not 0 < self.cfl <= 0.5:
            raise ValueError("h_factor > 0 and cfl in (0, 0.5] required")


def tait_pressure(rho: np.ndarray, cfg: WaveReflectionConfig) -> np.ndarray:
    """Tait EOS ``p = B[(rho/rho0)^gamma - 1]``."""
    B = cfg.bulk_modulus
    return B * ((rho / cfg.rho0) ** cfg.gamma - 1.0)


def linear_sound_speed(cfg: WaveReflectionConfig) -> float:
    """``c0 = sqrt(dp/drho)|_rho0`` for the Tait EOS."""
    return cfg.c0


def _build_wall_ghosts(x: np.ndarray, m: np.ndarray, rho: np.ndarray,
                       v: np.ndarray, cfg: WaveReflectionConfig
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror (ghost) particles for the rigid wall at x = L.

    For every fluid particle whose distance to the wall is smaller than the
    kernel support, a ghost is placed at ``x_g = 2 L - x_i`` with mirrored
    velocity and the same mass / density / pressure as its fluid twin.
    Returns ``(x_g, m_g, rho_g, v_g)`` (empty arrays when no particle is
    close enough to the wall).
    """
    L = cfg.L
    support = cfg.support
    dist = L - x
    near = (dist > 0.0) & (dist <= support)
    if not np.any(near):
        empty = np.empty(0)
        return empty, empty, empty, empty
    xg = 2.0 * L - x[near]
    return xg, m[near].copy(), rho[near].copy(), -v[near].copy()


def _sph_state(x: np.ndarray, rho: np.ndarray, v: np.ndarray,
               m: np.ndarray, cfg: WaveReflectionConfig
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One SPH evaluation on the extended set (fluid + wall ghosts).

    Returns ``(a, drho, rho_new)`` for the fluid particles only, where the
    sums run over fluid **and** ghost particles.  ``m`` is the (constant in
    time) Lagrangian fluid-particle mass array.
    """
    N = cfg.n_particles
    h = cfg.h
    support = cfg.support

    xg, mg, rhog, vg = _build_wall_ghosts(x, m, rho, v, cfg)
    n_g = xg.size

    if n_g:
        x_all = np.concatenate([x, xg])
        m_all = np.concatenate([m, mg])
        rho_all = np.concatenate([rho, rhog])
        v_all = np.concatenate([v, vg])
    else:
        x_all, m_all, rho_all, v_all = x, m, rho, v

    N_all = x_all.size
    rij = x_all[:, None] - x_all[None, :]
    abs_rij = np.abs(rij)
    mask = (abs_rij < support) & (abs_rij > 1e-15)
    w = np.where(mask, _quintic_w_1d(rij, h), 0.0)
    dw = np.where(mask, _quintic_dw_1d(rij, h), 0.0)

    # Density: the self-term m*W(0) MUST be included -- the discrete
    # partition of unity sum_j W((x_i-x_j)/h) = 1 holds only WITH the j=i
    # term.  The self-term is zero in the force/continuity sums
    # (dW(0) = 0, v_ii = 0), so the masked `w`/`dw` stay correct for those.
    w0 = float(_quintic_w_1d(np.array([0.0]), h)[0])
    w_density = w + np.eye(N_all) * w0
    rho_new_all = np.maximum(np.sum(m_all[None, :] * w_density, axis=1), 1e-6)
    rho_new = rho_new_all[:N]

    p_new = tait_pressure(rho_new, cfg)
    if n_g:
        p_all = np.concatenate([p_new, tait_pressure(rhog, cfg)])
        rho_safe_all = np.concatenate([np.maximum(rho_new, 1e-6),
                                       np.maximum(rhog, 1e-6)])
    else:
        p_all = p_new
        rho_safe_all = np.maximum(rho_new, 1e-6)

    # symmetric pressure momentum (sum over fluid + ghosts)
    pi_term = (p_all[:, None] / rho_safe_all[:, None] ** 2
               + p_all[None, :] / rho_safe_all[None, :] ** 2)
    a_all = -np.sum(m_all[None, :] * pi_term * dw, axis=1)
    a = a_all[:N]

    # continuity (sum over fluid + ghosts)
    vij = v_all[:, None] - v_all[None, :]
    drho_all = np.sum(m_all[None, :] * vij * dw, axis=1)
    drho = drho_all[:N]

    return a, drho, rho_new


@capability(
    id="sph.case.acoustic_wave_reflection",
    kind="acoustics",
    maturity="developing",
    wired=True,
    tested=True,
    verified=False,
    evidence={
        "grade": "NONE",
        "note": "1D SPH acoustic wave reflection at rigid wall: reflection coefficient R and wall pressure doubling p_wall/p_inc to be verified against linear acoustic theory (Kinsler & Frey 2000, Sec. 5.4).",
    },
)
def run_wave_reflection(cfg: WaveReflectionConfig,
                        output_times: Optional[List[float]] = None) -> dict:
    """Run the 1-D acoustic-wave-reflection SPH.

    Returns a dict with ``snapshots`` (list of ``{"t", "x", "rho", "v", "p"}``),
    ``config`` and ``diagnostics``.
    """
    cfg.validate()
    N = cfg.n_particles
    L = cfg.L
    k = cfg.k

    # regular lattice: x_i = (i + 0.5) * dx, i = 0..N-1
    x = (np.arange(N, dtype=np.float64) + 0.5) * cfg.dx
    # small-amplitude right-going wave (drho/rho0 = v/c0 = Ma)
    # p(x,0) = p0 cos(k x) traveling right
    rho = cfg.rho0 + cfg.density_amplitude * np.cos(k * x)
    v = cfg.velocity_amplitude * np.cos(k * x)

    # Lagrangian particle mass from the INITIAL density field: with a uniform
    # mass rho0*dx the summation density would be spatially constant and the
    # O(Ma) perturbation (the acoustic wave itself) would be lost.
    m = rho * cfg.dx

    if output_times is None:
        output_times = np.linspace(0.0, cfg.t_end, cfg.n_out).tolist()
    output_times = sorted(float(t) for t in output_times)

    t = 0.0
    step = 0
    max_steps = 200000
    snapshots = []
    out_idx = 0

    # record t = 0
    _, _, rho_init = _sph_state(x, rho, v, m, cfg)
    snapshots.append({
        "t": 0.0, "x": x.copy(), "rho": rho_init.copy(), "v": v.copy(),
        "p": tait_pressure(rho_init, cfg).copy(),
    })
    out_idx = 1

    while t < cfg.t_end - 1e-14 and step < max_steps:
        # acoustic CFL step
        max_signal = cfg.c0 + float(np.max(np.abs(v)))
        dt = cfg.cfl * cfg.h / (max_signal + 1e-12)
        dt = min(dt, cfg.t_end - t)
        if dt < 1e-14:
            break

        # ---- RK2 (midpoint) ----
        a0, drho0, _ = _sph_state(x, rho, v, m, cfg)

        # half-step state
        x_h = x + 0.5 * dt * v
        rho_h = rho + 0.5 * dt * drho0
        v_h = v + 0.5 * dt * a0

        a1, drho1, _ = _sph_state(x_h, rho_h, v_h, m, cfg)

        # full step
        x = x + dt * v_h
        rho = rho + dt * drho1
        v = v + dt * a1

        t += dt
        step += 1

        # record snapshots
        while out_idx < len(output_times) and t >= output_times[out_idx] - 1e-14:
            # Recompute density with ghosts for output
            _, _, rho_out = _sph_state(x, rho, v, m, cfg)
            snapshots.append({
                "t": output_times[out_idx], "x": x.copy(), "rho": rho_out.copy(),
                "v": v.copy(), "p": tait_pressure(rho_out, cfg).copy(),
            })
            out_idx += 1

    # diagnostics
    rho_mean_drift = float(np.mean(rho) - cfg.rho0) / cfg.rho0
    v_mean_drift = float(np.mean(v)) / cfg.c0

    return {
        "config": asdict(cfg),
        "snapshots": snapshots,
        "diagnostics": {
            "steps": step,
            "dt": dt,
            "density_mean_drift_rel": rho_mean_drift,
            "velocity_mean_drift_rel": v_mean_drift,
            "max_velocity": float(np.max(np.abs(v))),
        },
    }


def measure_reflection_coefficient(snapshots: List[dict], cfg: WaveReflectionConfig) -> dict:
    """Reflection coefficient R from the pressure field.

    After the first reflection, the pressure field is a superposition of
    incident and reflected waves.  The reflection coefficient R is the ratio
    of the reflected-wave amplitude to the incident-wave amplitude.

    For a rigid wall, R = 1 (amplitude preserved).
    """
    # Use the last snapshot (after reflection has returned)
    snap = snapshots[-1]
    t = snap["t"]
    x = snap["x"]
    p = snap["p"]

    # The incident wave is p_inc = p0 cos(k(x - c0 t))
    # The reflected wave is p_ref = R p0 cos(k(x + c0 t) + phi)
    # At the wall (x=L), v=0, so the reflected wave has the same phase as the
    # incident wave (R=1, phi=0).
    # So p(x,t) = p0 [cos(k(x - c0 t)) + cos(k(x + c0 t))]
    #            = 2 p0 cos(kx) cos(k c0 t)

    # We can measure R by comparing the pressure amplitude at the wall to the
    # incident amplitude.
    # Or by fitting the spatial profile.

    # Simple approach: measure the pressure amplitude at the wall region
    # (last few particles)
    wall_region = x > cfg.L - 2 * cfg.h
    p_wall_max = float(np.max(np.abs(p[wall_region])))
    p_inc = cfg.pressure_amplitude

    R_measured = p_wall_max / (2.0 * p_inc)  # For R=1, p_wall_max should be 2*p_inc

    return {
        "R_measured": R_measured,
        "p_wall_max": p_wall_max,
        "p_inc": p_inc,
    }


def measure_wall_pressure_doubling(snapshots: List[dict], cfg: WaveReflectionConfig) -> dict:
    """Wall pressure doubling p_wall / p_inc.

    For a rigid wall, p_wall = 2 p_inc, so the ratio should be 2.0.
    """
    snap = snapshots[-1]
    x = snap["x"]
    p = snap["p"]

    # Measure pressure at the wall region
    wall_region = x > cfg.L - 2 * cfg.h
    p_wall_max = float(np.max(np.abs(p[wall_region])))
    p_inc = cfg.pressure_amplitude

    doubling = p_wall_max / p_inc

    return {
        "doubling_measured": doubling,
        "p_wall_max": p_wall_max,
        "p_inc": p_inc,
    }
