"""2-D periodic SPH for the linear acoustic resonance box (SPH-ACOUSTIC-RESONANCE-2D).

Physics
-------
Small-amplitude standing acoustic waves in a doubly periodic square box of
side ``L`` (``rho0 = 1000``, Tait EOS with ``c0 = 20`` m/s).  The linear
acoustic eigenmodes of the box are

    phi_mn(x, y) = cos(2 pi m x / L) cos(2 pi n y / L),
    f_mn         = c0 sqrt(m^2 + n^2) / L,        m, n = 0, 1, 2, ...

(Lighthill, *Waves in Fluids* 1978, Sec. 1; Kinsler et al., *Fundamentals of
Acoustics* 2000, Sec. 5).  The benchmark initialises a single mode (m, n)
directly -- a zero-mean density perturbation at rest -- and verifies that the
2-D discrete SPH operators (pressure gradient + Tait EOS + particle motion)
reproduce the modal frequency without numerical frequency error.

For the Tait (barotropic) EOS

    p = B [(rho/rho0)^gamma - 1],   B = rho0 c0^2 / gamma

the linearised sound speed is ``c0 = sqrt(dp/drho)|_rho0`` exactly.  The
standing-wave initial state for mode (m, n) is

    rho(x, y, 0) = rho0 [1 + Ma cos(2 pi m x / L) cos(2 pi n y / L)]
    v(x, y, 0)   = 0

which evolves (linear theory) as

    rho - rho0 = rho0 Ma cos(2 pi m x / L) cos(2 pi n y / L) cos(omega t)
    v_x        = -c0 Ma sin(2 pi m x / L) cos(2 pi n y / L) sin(omega t)
    v_y        = -c0 Ma cos(2 pi m x / L) sin(2 pi n y / L) sin(omega t)

with ``omega = c0 k``, ``k = 2 pi sqrt(m^2 + n^2) / L``.

Numerics
--------
Lagrangian SPH on a doubly periodic square lattice (minimum-image convention,
no walls):

* **density** -- continuity form ``d rho_i/dt = sum_j m_j (v_i - v_j) . gradW_ij``
  (Monaghan 1992, eq. 2.8); the pair sum is antisymmetric so the total mass
  is conserved to round-off.
* **momentum** -- symmetric pressure form
  ``a_i = -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW_ij`` (Monaghan 1992,
  eq. 2.10); the pair contribution is antisymmetric under ``i <-> j`` so the
  discrete total momentum is conserved by construction.
* **EOS** -- Tait ``p = B[(rho/rho0)^gamma - 1]`` with ``B = rho0 c0^2/gamma``
  (Monaghan 1994); the benchmark uses ``gamma = 7`` (water-like).
* **kernel** -- 2-D cubic-spline kernel (support ``2 h``), re-used from
  :mod:`tensorsph.compressible.noh2d`.
* **neighbour search** -- periodic minimum-image pairs via a cKDTree on the
  3x3 image replication of the box (the fluid fills the whole box, so pairs
  straddle the periodic boundary; a plain cKDTree on the real particles would
  miss them -- see the note in :mod:`tensorsph.compressible.sedov2d`).
* **time integration** -- second-order midpoint (RK2) with a CFL step
  ``dt = cfl h / (c0 + max|v|)``; at ``cfl = 0.2`` the acoustic period is
  resolved by ~100+ steps, so the accumulated time-integration phase error is
  below 0.1 % of the total phase.
* **no artificial viscosity** -- the linear wave is non-dissipative; Monaghan
  AV (active only in compression) would add a spurious damping that is not
  part of the benchmark physics.  ``alpha_av = 0`` by default.

Measurement
-----------
The modal frequency is measured from the phase of the velocity Fourier mode

    V_mn(t) = sum_i v_{x,i} exp(-i 2 pi (m x_i + n y_i) / L)

For a standing wave started from rest, ``V_mn(t) = -i (c0 Ma N / 2) sin(omega t)``
(the counter-propagating lattice term vanishes), so the unwrapped phase is a
straight line with slope ``omega_measured`` and
``f_measured = omega_measured / (2 pi)``.  An independent cross-check is the
zero-crossing spacing of the density mode

    P_mn(t) = sum_i (rho_i - rho0) exp(-i 2 pi (m x_i + n y_i) / L)
            = (rho0 Ma N / 2) cos(omega t),

whose consecutive zero crossings are spaced by ``pi / omega``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ..compressible.noh2d import _cubic_dw_2d  # 2-D cubic-spline kernel (re-used)
from ..registry import capability  # noqa: E402  (capability registry, m25063)

__all__ = [
    "Resonance2DConfig",
    "run_resonance_2d",
    "measure_modal_frequency",
    "tait_pressure",
    "modal_frequency",
]


@dataclass
class Resonance2DConfig:
    """Configuration of the 2-D periodic acoustic-resonance-box SPH (SI units)."""

    #: particles per side (N = n_side^2)
    n_side: int = 40
    #: box side [m]
    L: float = 1.0
    #: reference density [kg/m^3]
    rho0: float = 1000.0
    #: EOS sound speed [m/s]
    c0: float = 20.0
    #: Tait exponent (water-like)
    gamma: float = 7.0
    #: Mach number of the perturbation (small-amplitude limit)
    Ma: float = 5e-4
    #: excited mode (m, n)
    mode: Tuple[int, int] = (1, 0)
    #: end time [s] (a few acoustic periods of the excited mode)
    t_end: float = 0.3
    #: smoothing length in units of the lattice spacing
    h_factor: float = 1.3
    #: CFL number for the acoustic step
    cfl: float = 0.2
    #: Monaghan artificial viscosity (0 = off; the linear wave is non-dissipative)
    alpha_av: float = 0.0
    beta_av: float = 0.0
    #: number of output snapshots (including t = 0)
    n_out: int = 241
    #: random seed (determinism; the lattice is regular so this is a no-op)
    seed: int = 0

    @property
    def n_particles(self) -> int:
        return self.n_side ** 2

    @property
    def dx(self) -> float:
        return self.L / self.n_side

    @property
    def h(self) -> float:
        return self.h_factor * self.dx

    @property
    def support(self) -> float:
        return 2.0 * self.h  # cubic-spline support

    @property
    def mass(self) -> float:
        return self.rho0 * self.L * self.L / self.n_particles

    @property
    def k(self) -> float:
        m, n = self.mode
        return 2.0 * math.pi * math.sqrt(m * m + n * n) / self.L

    @property
    def omega(self) -> float:
        return self.c0 * self.k

    @property
    def period(self) -> float:
        return 2.0 * math.pi / self.omega

    @property
    def bulk_modulus(self) -> float:
        return self.rho0 * self.c0**2 / self.gamma

    def validate(self) -> None:
        if self.n_side < 8:
            raise ValueError("n_side must be >= 8")
        if self.L <= 0 or self.rho0 <= 0 or self.c0 <= 0 or self.gamma <= 0:
            raise ValueError("L, rho0, c0 and gamma must be positive")
        if not 0 < self.Ma < 0.05:
            raise ValueError("Ma must be in the small-amplitude limit (0, 0.05)")
        if self.t_end <= 0:
            raise ValueError("t_end must be positive")
        if self.h_factor <= 0 or not 0 < self.cfl <= 0.5:
            raise ValueError("h_factor > 0 and cfl in (0, 0.5] required")
        m, n = self.mode
        if m < 0 or n < 0 or (m == 0 and n == 0):
            raise ValueError("mode (m, n) must be a non-zero mode with m, n >= 0")
        if self.support >= self.L / 2:
            raise ValueError("support must be < L/2 for the minimum-image search")


def tait_pressure(rho: np.ndarray, cfg: Resonance2DConfig) -> np.ndarray:
    """Tait EOS ``p = B[(rho/rho0)^gamma - 1]`` (barotropic, no cut-off)."""
    B = cfg.bulk_modulus
    return B * ((rho / cfg.rho0) ** cfg.gamma - 1.0)


def modal_frequency(cfg: Resonance2DConfig) -> float:
    """Closed-form modal frequency ``f_mn = c0 sqrt(m^2+n^2) / L`` [Hz]."""
    return cfg.c0 * math.sqrt(cfg.mode[0] ** 2 + cfg.mode[1] ** 2) / cfg.L


# --------------------------------------------------------------------------- #
# periodic neighbour search (minimum image via 3x3 image replication)
# --------------------------------------------------------------------------- #
def _pairs_periodic(x: np.ndarray, L: float, support: float):
    """Neighbour pairs (i<j, d, r) in the doubly periodic box.

    ``d = x_i - x_j`` (minimum image), ``r = |d|``.  The fluid fills the whole
    box, so pairs straddle the periodic boundary: a cKDTree on the 3x3 image
    replication of the box is exact for ``support < L/2`` (each original pair
    has exactly one image pair inside the support).
    """
    N = len(x)
    offsets = np.array([[ox, oy] for ox in (-L, 0.0, L) for oy in (-L, 0.0, L)])
    x_img = np.concatenate([x + off for off in offsets])  # (9N, 2)
    tree = cKDTree(x_img)
    pairs = tree.query_pairs(support, output_type="ndarray")
    if pairs.size == 0:
        return None
    i, j = pairs[:, 0], pairs[:, 1]
    # image index -> original particle index (block k of the concatenation is
    # x + offsets[k], so the particle index is the remainder, not the block)
    io, jo = i % N, j % N
    d = x_img[i] - x_img[j]
    # normalise each image pair to the original pair (a, b) with a < b: when
    # io > jo the pair is (jo, io) and the displacement must be negated
    # (d = x_a - x_b, the minimum image).  Filtering on the *image* ordering
    # would silently drop every pair whose minimum-image copy is stored in
    # reversed image order.
    swap = io > jo
    a = np.where(swap, jo, io)
    b = np.where(swap, io, jo)
    d = np.where(swap[:, None], -d, d)
    keep = a < b  # also drops io == jo (same particle, different image)
    a, b, d = a[keep], b[keep], d[keep]
    if a.size == 0:
        return None
    r = np.sqrt((d * d).sum(axis=1))
    inside = r < support
    a, b, d, r = a[inside], b[inside], d[inside], r[inside]
    # de-duplicate: an original pair whose raw separation is already the
    # minimum image appears once per image block (9 copies, all with the same
    # distance); keep one representative per original pair
    key = a.astype(np.int64) * N + b.astype(np.int64)
    _, first = np.unique(key, return_index=True)
    return a[first], b[first], d[first], r[first]


def _bc(idx, val, n):
    return np.bincount(idx, weights=val, minlength=n)


# --------------------------------------------------------------------------- #
# SPH rates
# --------------------------------------------------------------------------- #
def _forces(x: np.ndarray, rho: np.ndarray, v: np.ndarray,
            cfg: Resonance2DConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Acceleration and density rate for the 2-D periodic SPH state.

    Returns ``(a, drho)`` with
        a_i    = -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW_ij
        drho_i =  sum_j m_j (v_i - v_j) . gradW_ij
    """
    N = cfg.n_particles
    L = cfg.L
    h = cfg.h
    m = cfg.mass

    pr = _pairs_periodic(x, L, cfg.support)
    if pr is None:
        zero = np.zeros(N)
        return zero, np.zeros((N, 2))

    i, j, d, r = pr
    dw = _cubic_dw_2d(r, h)
    inv_r = 1.0 / np.maximum(r, 1e-12)
    gradx = dw * d[:, 0] * inv_r
    grady = dw * d[:, 1] * inv_r

    p = tait_pressure(rho, cfg)
    rho_safe = np.maximum(rho, 1e-6)

    # symmetric pressure form (pair-antisymmetric -> momentum conserved):
    # for pair (i, j) with d = x_i - x_j, grad = dW/dr * d / r:
    #   a_i -= m Q grad      (gradient of W w.r.t. x_i)
    #   a_j += m Q grad      (gradient of W w.r.t. x_j is -grad)
    pi_term = p[i] / rho_safe[i] ** 2 + p[j] / rho_safe[j] ** 2
    ax = _bc(j, m * pi_term * gradx, N) - _bc(i, m * pi_term * gradx, N)
    ay = _bc(j, m * pi_term * grady, N) - _bc(i, m * pi_term * grady, N)
    a = np.stack([ax, ay], axis=1)

    # continuity (pair-antisymmetric -> mass conserved)
    vijx = v[i, 0] - v[j, 0]
    vijy = v[i, 1] - v[j, 1]
    uij_grad = vijx * gradx + vijy * grady
    drho = _bc(i, m * uij_grad, N) + _bc(j, m * uij_grad, N)

    return a, drho


# --------------------------------------------------------------------------- #
# main run
# --------------------------------------------------------------------------- #
@capability(
    id="sph.case.acoustic_resonance_2d",
    kind="acoustics",
    maturity="mature",
    wired=True,
    tested=True,
    verified=True,
    test_path="tests/test_acoustic_resonance_2d.py",
    evidence={
        "grade": "ANALYTIC",
        "max_error_pct": 1.53,
        "note": "2D periodic SPH linear acoustic resonance box: measured modal "
                "frequencies f_mn vs the closed form c0 sqrt(m^2+n^2)/L "
                "(Lighthill 1978 Sec. 1; Kinsler et al. 2000 Sec. 5).  "
                "m1n0: 20.079/20.178 Hz @ L/dx=40/80 (rel_err 0.40%/0.89%); "
                "m2n0: 39.388/40.161 Hz @ 40/80 (rel_err 1.53%/0.40%); all "
                "<= 2% tolerance (m32137); evidence in "
                "benchmarks/SPH-ACOUSTIC-RESONANCE-2D/results.json.  Re-uses "
                "the 2D cubic-spline kernel and Tait-EOS/RK2 machinery of the "
                "verified 1D acoustic wave tube (m30810) and the periodic 2D "
                "machinery of noh2d/sedov2d; periodic minimum-image pair "
                "search via 3x3 image replication.",
    },
)
def run_resonance_2d(cfg: Resonance2DConfig,
                     output_times: Optional[List[float]] = None) -> dict:
    """Run the 2-D periodic acoustic-resonance-box SPH.

    Returns a dict with ``snapshots`` (list of ``{"t", "x", "rho", "v", "p"}``),
    ``config`` and ``diagnostics`` (steps, dt, mean-density / mean-velocity
    drift -- the wave is a zero-mean perturbation, so any secular drift of the
    mean is a numerical artifact).
    """
    cfg.validate()
    N = cfg.n_particles
    L = cfg.L
    m, n = cfg.mode

    # regular periodic lattice (cell centres)
    coords = (np.arange(cfg.n_side) + 0.5) * cfg.dx
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    x = np.stack([gx.ravel(), gy.ravel()], axis=1)

    # standing-wave initial state: zero-mean density perturbation, at rest
    theta = 2.0 * math.pi * (m * x[:, 0] + n * x[:, 1]) / L
    # cos(2 pi m x / L) cos(2 pi n y / L) = 0.5 [cos(2 pi m x/L - 2 pi n y/L)
    #                                          + cos(2 pi m x/L + 2 pi n y/L)]
    # but the direct product is exact on the lattice and cheaper:
    rho = cfg.rho0 * (1.0 + cfg.Ma * np.cos(2.0 * math.pi * m * x[:, 0] / L)
                      * np.cos(2.0 * math.pi * n * x[:, 1] / L))
    v = np.zeros((N, 2))

    if output_times is None:
        output_times = np.linspace(0.0, cfg.t_end, cfg.n_out).tolist()
    output_times = sorted(float(t) for t in output_times)

    t = 0.0
    step = 0
    max_steps = 400000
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
        max_signal = cfg.c0 + float(np.max(np.sqrt((v * v).sum(axis=1))))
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
    v_mean_drift = float(np.max(np.abs(np.mean(v, axis=0)))) / cfg.c0

    return {
        "config": asdict(cfg),
        "snapshots": snapshots,
        "diagnostics": {
            "steps": step,
            "dt": dt,
            "density_mean_drift_rel": rho_mean_drift,
            "velocity_mean_drift_rel": v_mean_drift,
            "max_velocity": float(np.max(np.sqrt((v * v).sum(axis=1)))),
        },
    }


def measure_modal_frequency(snapshots: List[dict], cfg: Resonance2DConfig) -> dict:
    """Modal frequency from the density Fourier mode of the standing wave.

    For a standing wave started from rest the density mode

        P_mn(t) = sum_i (rho_i - rho0) exp(-i 2 pi (m x_i + n y_i) / L)
                = (rho0 Ma N / 2) cos(omega t)

    is a clean real cosine, so ``f_measured`` is obtained by a non-linear
    least-squares fit ``P(t) = A cos(omega t + phi)`` (initial guess from the
    zero-crossing spacing).  The velocity mode is *not* used for the primary
    measurement: for a standing wave it is purely imaginary and sign-changing,
    so its phase is a square wave between -pi/2 and +pi/2 (not a smooth line)
    and a phase-slope fit is ill-posed.  The zero-crossing spacing of the
    density mode is reported as an independent cross-check.
    """
    m, n = cfg.mode
    times = np.array([s["t"] for s in snapshots])
    x = np.array([s["x"] for s in snapshots])
    rho = np.array([s["rho"] for s in snapshots])

    phase_arg = 2.0 * math.pi * (m * x[:, :, 0] + n * x[:, :, 1]) / cfg.L
    basis = np.exp(-1j * phase_arg)  # (T, N)

    # density mode (primary measurement): a clean real cosine for a standing wave
    Pmn = np.sum((rho - cfg.rho0) * basis, axis=1)
    amp_p = np.abs(Pmn)
    P = np.real(Pmn)

    # --- initial guess for omega from the zero-crossing spacing ---
    sign = np.sign(P)
    sign[sign == 0] = 1
    cross = np.where(np.diff(sign) != 0)[0]
    f_zero_cross = None
    omega_guess = None
    if len(cross) >= 2:
        k = np.arange(len(cross))
        tc = times[cross + 1]
        coef_z, *_ = np.linalg.lstsq(np.vstack([np.ones_like(k), k]).T, tc,
                                    rcond=None)
        half_period = float(coef_z[1])
        if half_period > 0:
            f_zero_cross = float(1.0 / (2.0 * half_period))
            omega_guess = 2.0 * math.pi * f_zero_cross

    # --- non-linear least-squares fit P(t) = A cos(omega t + phi) ---
    from scipy.optimize import least_squares

    def resid(p):
        A, omega, phi = p
        return A * np.cos(omega * times + phi) - P

    if omega_guess is not None and omega_guess > 0:
        p0 = [float(np.max(np.abs(P))), omega_guess, 0.0]
    else:
        # fallback: dominant FFT frequency
        from numpy.fft import rfft, rfftfreq
        dt = times[1] - times[0]
        spec = np.abs(rfft(P - P.mean()))
        freqs = rfftfreq(len(P), dt)
        f0 = float(freqs[np.argmax(spec[1:]) + 1])
        p0 = [float(np.max(np.abs(P))), 2.0 * math.pi * f0, 0.0]

    sol = least_squares(resid, p0, method="lm")
    A_fit, omega_fit, phi_fit = sol.x
    f_measured = float(omega_fit / (2.0 * math.pi))

    # fit residual (in units of the amplitude) as a goodness-of-fit diagnostic
    fit = A_fit * np.cos(omega_fit * times + phi_fit)
    resid_rms = float(np.sqrt(np.mean((fit - P) ** 2)) / max(abs(A_fit), 1e-30))

    return {
        "f_measured": f_measured,
        "omega_measured": float(omega_fit),
        "fit_amplitude": float(A_fit),
        "fit_phase": float(phi_fit),
        "fit_residual_rms_rel": resid_rms,
        "f_zero_cross_check": f_zero_cross,
        "density_mode_amplitude_mean": float(np.mean(amp_p)),
        "density_mode_amplitude_min": float(np.min(amp_p)),
        "times": times.tolist(),
        "Pmn_real": P.tolist(),
    }
