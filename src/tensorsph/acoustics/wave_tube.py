"""1-D periodic SPH for the linear acoustic wave tube (SPH-ACOUSTIC-WAVE-TUBE).

Physics
-------
Small-amplitude (Ma ~ 5e-4) sinusoidal pressure/density perturbation in a
quiescent fluid (``rho0 = 1000``, Tait EOS with ``c0 = 20`` m/s) in a periodic
1-D tube of length ``L = lambda = 1.0`` m.  The linear acoustic wave

    p(x, t) = p0 cos(k x - omega t),   omega = c0 k

propagates at the EOS sound speed ``c0 = sqrt(dp/drho)|_rho0``
(Lighthill, *Waves in Fluids* 1978, Sec. 1; Kinsler et al., *Fundamentals of
Acoustics* 2000, Sec. 5).  The test is that the discrete SPH operators
(pressure gradient + Tait EOS + particle motion) reproduce this dispersion
relation without numerical phase error.

For the Tait (barotropic) EOS

    p = B [(rho/rho0)^gamma - 1],   B = rho0 c0^2 / gamma

the linearised sound speed is ``c0 = sqrt(dp/drho)|_rho0`` exactly, and the
right-going small-amplitude wave has the self-consistent initial state

    rho(x, 0) = rho0 + rho0 Ma cos(k x)
    v(x, 0)   = c0 Ma cos(k x)          (drho/rho0 = v/c0 = Ma)

so that the pressure amplitude is ``p0 = rho0 c0^2 Ma`` (200 Pa for the
benchmark numbers).

Numerics
--------
Lagrangian SPH on a periodic 1-D lattice (minimum-image convention, no walls):

* **density** -- continuity form ``d rho_i/dt = sum_j m_j (v_i - v_j) dW_ij/dx``
  (Monaghan 1992, eq. 2.8); the pair sum is antisymmetric so the total mass is
  conserved to round-off.
* **momentum** -- symmetric pressure form
  ``a_i = -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) dW_ij/dx`` (Monaghan 1992,
  eq. 2.10); the pair contribution is antisymmetric under ``i <-> j`` so the
  discrete total momentum is conserved by construction.
* **EOS** -- Tait ``p = B[(rho/rho0)^gamma - 1]`` with ``B = rho0 c0^2/gamma``
  (Monaghan 1994); the benchmark uses ``gamma = 7`` (water-like).
* **kernel** -- 1-D quintic B-spline (support ``3 h``, ``C4``), re-used from
  :mod:`tensorsph.wcsph.sod_shock`; the smooth kernel keeps the modified
  wavenumber of the discrete gradient within ~1 % of ``k`` at the benchmark
  resolutions (``k h ~ 0.2``).
* **time integration** -- second-order midpoint (RK2) with a CFL step
  ``dt = cfl h / (c0 + max|v|)``; at ``cfl = 0.2`` the acoustic period is
  resolved by ~150 steps, so the accumulated time-integration phase error is
  below 0.1 % of the total phase (measured in the benchmark).
* **no artificial viscosity** -- the linear wave is non-dissipative; Monaghan
  AV (active only in compression) would add a spurious damping that is not part
  of the benchmark physics.  ``alpha_av = 0`` by default.

Measurement
-----------
The wave speed is measured from the phase of the spatial Fourier mode of the
density perturbation:

    P_k(t) = sum_i (rho_i - rho0) exp(-i k x_i)

For a right-going wave ``rho = rho0 + drho cos(kx - omega t)`` this is
``P_k(t) = (drho N / 2) exp(-i omega t)`` (the counter-propagating term
``sum_i exp(-2i k x_i)`` vanishes on the lattice), so
``omega_measured = -d(angle P_k)/dt`` and ``c_measured = omega_measured / k``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from ..wcsph.sod_shock import _quintic_w_1d, _quintic_dw_1d
from ..registry import capability  # noqa: E402  (capability registry, m25063)

__all__ = [
    "WaveTubeConfig",
    "run_wave_tube",
    "measure_wave_speed",
    "tait_pressure",
    "linear_sound_speed",
]


@dataclass
class WaveTubeConfig:
    """Configuration of the 1-D periodic acoustic-wave-tube SPH (SI units)."""

    #: number of particles = lambda / dx (resolution)
    n_particles: int = 40
    #: tube length = one wavelength [m]
    L: float = 1.0
    #: reference density [kg/m^3]
    rho0: float = 1000.0
    #: EOS sound speed [m/s]
    c0: float = 20.0
    #: Tait exponent (water-like)
    gamma: float = 7.0
    #: Mach number of the perturbation (small-amplitude limit)
    Ma: float = 5e-4
    #: end time = 2 acoustic periods [s]
    t_end: float = 0.1
    #: smoothing length in units of the lattice spacing
    h_factor: float = 1.3
    #: CFL number for the acoustic step
    cfl: float = 0.2
    #: Monaghan artificial viscosity (0 = off; the linear wave is non-dissipative)
    alpha_av: float = 0.0
    beta_av: float = 0.0
    #: number of output snapshots (including t = 0)
    n_out: int = 41
    #: random seed (determinism; the lattice is regular so this is a no-op)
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
        return 3.0 * self.h  # quintic support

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


def tait_pressure(rho: np.ndarray, cfg: WaveTubeConfig) -> np.ndarray:
    """Tait EOS ``p = B[(rho/rho0)^gamma - 1]`` (barotropic, no cut-off)."""
    B = cfg.bulk_modulus
    return B * ((rho / cfg.rho0) ** cfg.gamma - 1.0)


def linear_sound_speed(cfg: WaveTubeConfig) -> float:
    """``c0 = sqrt(dp/drho)|_rho0`` for the Tait EOS (closed form)."""
    return cfg.c0


def _pair_geometry(x: np.ndarray, L: float) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-image pair separations ``r_ij = x_i - x_j`` on the torus.

    Returns the signed separation and its absolute value, both ``(N, N)``.
    """
    rij = x[:, None] - x[None, :]
    # wrap to [-L/2, L/2): the periodic image is the nearest one
    rij = rij - L * np.round(rij / L)
    return rij, np.abs(rij)


def _forces(x: np.ndarray, rho: np.ndarray, v: np.ndarray,
            cfg: WaveTubeConfig) -> tuple[np.ndarray, np.ndarray]:
    """Acceleration and density rate for the 1-D periodic SPH state.

    Returns ``(a, drho)`` with
        a_i    = -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) dW_ij/dx
        drho_i =  sum_j m_j (v_i - v_j)                 dW_ij/dx
    """
    N = cfg.n_particles
    L = cfg.L
    h = cfg.h
    support = cfg.support
    m = cfg.rho0 * cfg.dx  # uniform particle mass

    rij, abs_rij = _pair_geometry(x, L)
    mask = (abs_rij < support) & (abs_rij > 1e-15)
    # dW_ij/dx = dW/dr * sign(x_i - x_j)  (gradient w.r.t. x_i)
    dw = np.where(mask, _quintic_dw_1d(rij, h), 0.0)

    p = tait_pressure(rho, cfg)
    rho_safe = np.maximum(rho, 1e-6)

    # symmetric pressure form (pair-antisymmetric -> momentum conserved)
    pi_term = p[:, None] / rho_safe[:, None] ** 2 + p[None, :] / rho_safe[None, :] ** 2
    a = -np.sum(m * pi_term * dw, axis=1)

    # continuity (pair-antisymmetric -> mass conserved)
    vij = v[:, None] - v[None, :]
    drho = np.sum(m * vij * dw, axis=1)

    return a, drho


@capability(
    id="sph.case.acoustic_wave_tube",
    kind="acoustics",
    maturity="mature",
    wired=True,
    tested=True,
    verified=True,
    test_path="tests/test_acoustic_wave_tube.py",
    evidence={
        "grade": "ANALYTIC",
        "max_error_pct": 0.86,
        "note": "1D periodic SPH linear acoustic wave: k-mode Fourier phase "
                "measurement gives c=19.829/19.978 m/s (lambda/dx=40/80) vs the "
                "Tait-EOS sound speed c0=20 m/s (rel_err -0.86%/-0.11%, <2% "
                "tolerance); independent modified-wavenumber check k_eff/k=0.991/"
                "0.999 matches; 9 regression tests pass (m30810); evidence in "
                "benchmarks/acoustic_wave_tube/results.json",
    },
)
def run_wave_tube(cfg: WaveTubeConfig,
                   output_times: Optional[List[float]] = None) -> dict:
    """Run the 1-D periodic acoustic-wave-tube SPH.

    Returns a dict with ``snapshots`` (list of ``{"t", "x", "rho", "v", "p"}``),
    ``config`` and ``diagnostics`` (steps, dt, mean-density / mean-velocity
    drift -- the wave is a zero-mean perturbation, so any secular drift of the
    mean is a numerical artifact).
    """
    cfg.validate()
    N = cfg.n_particles
    L = cfg.L
    k = cfg.k

    # regular periodic lattice: x_i = i * dx, i = 0..N-1
    x = np.arange(N, dtype=np.float64) * cfg.dx
    # small-amplitude right-going wave (drho/rho0 = v/c0 = Ma)
    rho = cfg.rho0 + cfg.density_amplitude * np.cos(k * x)
    v = cfg.velocity_amplitude * np.cos(k * x)

    if output_times is None:
        output_times = np.linspace(0.0, cfg.t_end, cfg.n_out).tolist()
    output_times = sorted(float(t) for t in output_times)

    t = 0.0
    step = 0
    max_steps = 200000
    snapshots = []
    out_idx = 0

    # record t = 0
    snapshots.append({
        "t": 0.0, "x": x.copy(), "rho": rho.copy(), "v": v.copy(),
        "p": tait_pressure(rho, cfg).copy(),
    })
    out_idx = 1

    while t < cfg.t_end - 1e-14 and step < max_steps:
        # acoustic CFL step
        max_signal = cfg.c0 + float(np.max(np.abs(v)))
        dt = cfg.cfl * cfg.h / (max_signal + 1e-12)
        dt = min(dt, cfg.t_end - t)
        if dt < 1e-14:
            break

        # ---- RK2 (midpoint): two force evaluations per step ----
        a0, drho0 = _forces(x, rho, v, cfg)

        # half-step state
        x_h = x + 0.5 * dt * v
        rho_h = rho + 0.5 * dt * drho0
        v_h = v + 0.5 * dt * a0
        # wrap positions back onto the torus
        x_h = x_h - L * np.floor(x_h / L)

        a1, drho1 = _forces(x_h, rho_h, v_h, cfg)

        # full step
        x = x + dt * v_h
        rho = rho + dt * drho1
        v = v + dt * a1
        x = x - L * np.floor(x / L)

        t += dt
        step += 1

        # record snapshots at the requested times
        while out_idx < len(output_times) and t >= output_times[out_idx] - 1e-14:
            snapshots.append({
                "t": output_times[out_idx], "x": x.copy(), "rho": rho.copy(),
                "v": v.copy(), "p": tait_pressure(rho, cfg).copy(),
            })
            out_idx += 1

    # diagnostics: the wave is a zero-mean perturbation, so the meaningful
    # conservation checks are the secular drift of the mean density / velocity
    # and the preservation of the Fourier amplitude (no numerical damping).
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


def measure_wave_speed(snapshots: List[dict], cfg: WaveTubeConfig) -> dict:
    """Wave speed from the phase of the spatial Fourier mode of ``rho - rho0``.

    ``P_k(t) = sum_i (rho_i - rho0) exp(-i k x_i)``; for a right-going wave the
    phase is ``-omega t``, so ``c_measured = -dphi/dt / k`` (linear fit over the
    unwrapped phase).  Returns ``c_measured``, ``omega_measured``, the phase
    fit residual and the per-snapshot Fourier amplitudes.
    """
    k = cfg.k
    times = np.array([s["t"] for s in snapshots])
    x = np.array([s["x"] for s in snapshots])
    rho = np.array([s["rho"] for s in snapshots])

    drho = rho - cfg.rho0
    # spatial Fourier coefficient of the k-mode (particles are ~stationary:
    # Ma = 5e-4 so the displacement over 2 periods is 0.1 % of the wavelength)
    Pk = np.sum(drho * np.exp(-1j * k * x), axis=1)
    amp = np.abs(Pk)
    phase = np.unwrap(np.angle(Pk))

    # linear fit: phase(t) = phase0 - omega_measured * t
    A = np.vstack([np.ones_like(times), times]).T
    coef, *_ = np.linalg.lstsq(A, phase, rcond=None)
    phase0, slope = coef
    omega_measured = -slope
    c_measured = omega_measured / k

    # fit residual (rad) as a phase-error diagnostic
    phase_fit = phase0 - omega_measured * times
    resid = float(np.max(np.abs(phase - phase_fit)))

    return {
        "c_measured": float(c_measured),
        "omega_measured": float(omega_measured),
        "phase0": float(phase0),
        "phase_fit_residual_rad": resid,
        "fourier_amplitude_mean": float(np.mean(amp)),
        "fourier_amplitude_min": float(np.min(amp)),
        "fourier_amplitude_max": float(np.max(amp)),
        "times": times.tolist(),
        "phase": phase.tolist(),
    }
