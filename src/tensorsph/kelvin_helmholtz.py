"""CASE-SPH-KELVIN-HELMHOLTZ: two-layer shear-flow instability in a periodic box.

This module is the *case* layer (``CASE-SPH-KELVIN-HELMHOLTZ`` in the case
pool).  It reuses the shared two-phase (density-contrast) machinery of
:mod:`tensorsph.rayleigh_taylor` -- per-particle reference density, number
(volume) density, symmetric density-contrast pressure force -- and adds only
what a *shear-driven* (``g = 0``) instability needs:

* a **periodic box in both ``x`` and ``y``** (``Lx = Ly = 2 pi``, no walls, no
  wall particles): the two-layer column wraps around, so the upper layer
  (``rho1``, ``U1``) and the lower layer (``rho2``, ``U2``) meet at the
  interface ``y = pi`` and again at ``y = 0`` through the periodic boundary;
* a **velocity jump** ``U1 = +dU/2``, ``U2 = -dU/2`` (``dU = 1.0`` m/s) instead
  of the Rayleigh-Taylor buoyancy drive;
* a **single-Fourier-mode interface kick** ``eta0 cos(k x)`` with ``k = 1.0``
  1/m (one wavelength across ``Lx``), decaying ``exp(-k |y - y_int|)`` away
  from the interface so the run starts inside the linear mode;
* an **independent reference**: the linear Kelvin-Helmholtz dispersion
  relation for two uniform streams (Drazin & Reid 1981, *Hydrodynamic
  Stability*, CUP, ch. 3),

  .. math::

      \\omega = k\\,\\frac{\\rho_1 U_1 + \\rho_2 U_2}{\\rho_1+\\rho_2}
               \\pm i\\,k\\,\\frac{\\sqrt{\\rho_1\\rho_2}\\,(U_1-U_2)}
                        {\\rho_1+\\rho_2}

  whose imaginary part (the *growth rate* of the interface amplitude) is
  ``sigma = k sqrt(rho1 rho2) dU / (rho1 + rho2)``.  The real part is the
  mean-flow advection ``omega_r = k dU (rho1 - rho2) / (2 (rho1 + rho2))``.

Reference-value note (honest)
-----------------------------
The benchmark spec (m31074) quotes ``omega = 0.166667`` 1/s from
``omega^2 = (k^2 dU^2/4) (rho1-rho2)^2/(rho1+rho2)^2``.  That expression is
algebraically the **real part** (mean-flow advection) of the dispersion
relation above -- ``k dU (rho1-rho2)/(2 (rho1+rho2)) = 0.166667`` -- *not* the
growth rate.  The growth rate (imaginary part) for the same parameters is
``sigma = k sqrt(rho1 rho2) dU/(rho1+rho2) = 0.471405`` 1/s.  The two are
distinguished by the ``sqrt(rho1 rho2)`` vs ``(rho1-rho2)/2`` factor: the
spec's formula vanishes for equal densities (where the classic vortex-sheet
result is ``k dU/2``), while the correct one does not.  This module therefore
gates the *measured growth rate* against ``sigma = 0.471405`` (the imaginary
part) and reports the spec's ``0.166667`` as the advection real part, with the
derivation in ``benchmarks/SPH-KELVIN-HELMHOLTZ/verdict.json``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .droplet_impact import (
    cubic_spline_kernel,
    lattice_kernel_sum,
    pair_kernels,
)
from .neighbor_search import cell_linked_pairs

__all__ = [
    "KHConfig", "build_box", "periodic_pairs_2d", "min_image_2d",
    "number_density_2d", "kh_rhs", "interface_centroid", "modal_amplitude",
    "theory_growth_rate", "run_case", "stable_dt",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class KHConfig:
    """Two-layer Kelvin-Helmholtz box, periodic in x and y.

    SI units throughout.  ``n`` is the number of particles per box side
    (``dx = Lx / n``); the box is square (``Lx = Ly = 2 pi``) so one Fourier
    mode ``k = 1.0`` fits exactly one wavelength across ``Lx``.
    """

    Lx: float = 2.0 * math.pi
    Ly: float = 2.0 * math.pi
    n: int = 64                    # particles per side
    h_factor: float = 1.3          # smoothing length / dx
    rho1: float = 1000.0           # upper layer density [kg/m^3]
    rho2: float = 500.0            # lower layer density [kg/m^3]
    U1: float = 0.5                # upper layer velocity [m/s]
    U2: float = -0.5               # lower layer velocity [m/s]
    k: float = 1.0                 # perturbation wavenumber [1/m]
    amplitude: float = 0.01        # initial interface amplitude [m]
    gamma: float = 7.0             # Tait exponent [-]
    sound_speed: float = 40.0      # artificial acoustic speed c0 [m/s]
    viscosity: float = 0.0         # kinematic viscosity [m^2/s] (inviscid)
    t_end: float = 5.0             # simulated time [s]
    max_courant: float = 0.25      # acoustic Courant number [-]
    safety_dt: float = 0.9
    output_every: int = 10
    pair_rebuild_every: int = 20
    fit_lo: float = 0.6   # growth-rate fit window start [s]
    fit_hi: float = 1.2   # growth-rate fit window end [s] (before roll-up)
    time_integrator: str = "euler"  # "euler" (symplectic) or "rk2"
    device: str = "cpu"
    dtype: str = "float64"

    # ---- derived -----------------------------------------------------------
    @property
    def dx(self) -> float:
        return self.Lx / self.n

    @property
    def h(self) -> float:
        return self.h_factor * self.dx

    @property
    def dU(self) -> float:
        return self.U1 - self.U2

    @property
    def atwood(self) -> float:
        return (self.rho1 - self.rho2) / (self.rho1 + self.rho2)

    @property
    def torch_dtype(self) -> torch.dtype:
        return {"float32": torch.float32, "float64": torch.float64}[self.dtype]


# --------------------------------------------------------------------------- #
# Initial condition
# --------------------------------------------------------------------------- #

def build_box(cfg: KHConfig, perturb: bool = True) -> dict:
    """Square lattice of the two-layer periodic box.

    Particles with ``y > pi`` carry ``rho0 = rho1`` (upper, ``U1``), particles
    with ``y < pi`` carry ``rho0 = rho2`` (lower, ``U2``).  The interface is
    ``y = pi``.  The single-Fourier-mode kick displaces the lattice with the
    divergence-free linear eigenfunction

    ``xi_y = eta0 cos(kx) e^{-k|y-pi|}``,  ``xi_x = -+ eta0 sin(kx) e^{-k|y-pi|}``

    (sign flips across the interface), so the run starts inside the growing
    mode instead of radiating an acoustic transient from a discontinuous kick.
    """
    dt = cfg.torch_dtype
    dev = cfg.device
    n = cfg.n
    dx = cfg.dx
    k = cfg.k
    line = (torch.arange(n, dtype=dt, device=dev) + 0.5) * dx
    gx, gy = torch.meshgrid(line, line, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    y_ref = pos[:, 1].clone()

    is_upper = y_ref >= math.pi
    rho0 = torch.where(is_upper, torch.full_like(y_ref, cfg.rho1),
                       torch.full_like(y_ref, cfg.rho2))
    volume0 = torch.full((pos.shape[0],), dx * dx, dtype=dt)
    mass = rho0 * volume0

    if perturb and cfg.amplitude != 0.0:
        decay = torch.exp(-k * (y_ref - math.pi).abs())
        sign = torch.where(is_upper, torch.ones_like(y_ref),
                           -torch.ones_like(y_ref))
        pos[:, 0] = pos[:, 0] + sign * cfg.amplitude * torch.sin(
            k * pos[:, 0]) * decay
        pos[:, 1] = y_ref + cfg.amplitude * torch.cos(
            k * pos[:, 0]) * decay

    # base velocity: the two-layer step (x only), plus the linear-mode vertical
    # kick (the horizontal part of the eigenfunction is carried by the
    # displacement).  The y-component of the base state is zero: the two layers
    # slide past each other in x, which is the shear that drives the KH mode.
    vel = torch.zeros((pos.shape[0], 2), dtype=dt, device=dev)
    vel[:, 0] = torch.where(is_upper, torch.full_like(y_ref, cfg.U1),
                            torch.full_like(y_ref, cfg.U2))
    if perturb and cfg.amplitude != 0.0:
        # u_y = sigma eta0 cos(kx) e^{-k|y-pi|} (the growing-mode velocity)
        sigma = theory_growth_rate(cfg)["sigma"]
        vel[:, 1] = vel[:, 1] + sigma * cfg.amplitude * torch.cos(
            k * pos[:, 0]) * torch.exp(-k * (y_ref - math.pi).abs())

    return {
        "pos": pos, "mass": mass, "rho0": rho0, "is_upper": is_upper,
        "volume0": volume0, "y_ref": y_ref, "vel": vel,
    }


# --------------------------------------------------------------------------- #
# Periodic pair search (both x and y)
# --------------------------------------------------------------------------- #

def periodic_pairs_2d(pos: torch.Tensor, cutoff: float, Lx: float,
                      Ly: float) -> torch.Tensor:
    """Unordered pairs of a cloud periodic in *both* ``x`` and ``y``.

    The cloud is duplicated at the three periodic images ``(x+Lx, y)``,
    ``(x, y+Ly)`` and ``(x+Lx, y+Ly)``; ``cell_linked_pairs`` runs on the
    ``4N``-particle cloud and only pairs whose first member is a *real*
    particle (``i < N``) are kept, with the image partner folded back by
    ``mod N``.  Every real neighbour appears exactly once (the box is far
    larger than the cutoff, so no particle has two images within support), and
    image-image pairs -- which would duplicate the real-real ones -- are
    dropped by the ``i < N`` rule.  The returned ``(i, j)`` are not sorted
    (``i`` may exceed ``j`` after folding); the RHS is symmetric so this is
    harmless, and it matches the convention of
    :func:`tensorsph.rayleigh_taylor.periodic_pairs`.
    """
    n = pos.shape[0]
    if n < 2:
        return torch.empty((0, 2), dtype=torch.long, device=pos.device)
    dt = pos.dtype
    dev = pos.device
    sx = torch.tensor([Lx, 0.0], dtype=dt, device=dev)
    sy = torch.tensor([0.0, Ly], dtype=dt, device=dev)
    sxy = torch.tensor([Lx, Ly], dtype=dt, device=dev)
    big = torch.cat((pos, pos + sx, pos + sy, pos + sxy), dim=0)
    pairs = cell_linked_pairs(big, cutoff)
    if pairs.numel() == 0:
        return pairs
    i, j = pairs.unbind(dim=1)
    keep = i < n
    i = i[keep]
    j = j[keep]
    j = torch.remainder(j, n)
    return torch.stack((i, j), dim=1)


def min_image_2d(sep: torch.Tensor, Lx: float, Ly: float) -> torch.Tensor:
    """Minimum image of a separation in a box periodic in x and y."""
    out = sep.clone()
    out[:, 0] = out[:, 0] - Lx * torch.round(out[:, 0] / Lx)
    out[:, 1] = out[:, 1] - Ly * torch.round(out[:, 1] / Ly)
    return out


def number_density_2d(pos: torch.Tensor, pairs: torch.Tensor, h: float,
                      Lx: float, Ly: float) -> torch.Tensor:
    """Dimensionless kernel sum ``delta_i = sum_j W_ij + W_ii`` (self term)."""
    n = pos.shape[0]
    dt, dev = pos.dtype, pos.device
    self_w = float(cubic_spline_kernel(
        torch.zeros(1, dtype=dt, device=dev), h)[0])
    delta = torch.full((n,), self_w, dtype=dt, device=dev)
    if pairs.numel() == 0:
        return delta
    i, j = pairs.unbind(dim=1)
    sep = min_image_2d(pos[i] - pos[j], Lx, Ly)
    w = cubic_spline_kernel(sep.norm(dim=1), h)
    delta = delta.index_add(0, i, w)
    return delta.index_add(0, j, w)


# --------------------------------------------------------------------------- #
# RHS
# --------------------------------------------------------------------------- #

def kh_rhs(pos, vel, mass, rho0, cfg: KHConfig, pairs=None, ref=None):
    """Acceleration and state of the two-layer periodic box (``g = 0``).

    Returns ``(rho, pressure, acc, ratio)`` where ``ratio = delta / delta_ref``
    is each particle's own-phase compression.  The pressure force is the
    density-contrast symmetric form (Grenier et al. 2009) used by
    :func:`tensorsph.rayleigh_taylor.two_phase_rhs`; there is no gravity and no
    viscosity (``nu = 0``), so the only drive is the velocity shear.
    """
    h = cfg.h
    n = pos.shape[0]
    dt, dev = pos.dtype, pos.device
    if pairs is None:
        pairs = periodic_pairs_2d(pos, 2.0 * h, cfg.Lx, cfg.Ly)

    if ref is None:
        delta_ref = number_density_2d(pos, pairs, h, cfg.Lx, cfg.Ly)
        s0 = torch.ones(n, dtype=dt, device=dev)
    else:
        delta_ref, s0 = ref
    delta = number_density_2d(pos, pairs, h, cfg.Lx, cfg.Ly)
    ratio = ((delta / delta_ref).clamp_min(0.5) * s0).clamp_min(0.5)
    rho = rho0 * ratio
    bulk = rho0 * cfg.sound_speed ** 2 / cfg.gamma
    pressure = (bulk * (ratio.pow(cfg.gamma) - 1.0)).clamp_min(0.0)

    if pairs.numel() == 0:
        return rho, pressure, torch.zeros_like(pos), ratio

    i, j = pairs.unbind(dim=1)
    sep = min_image_2d(pos[i] - pos[j], cfg.Lx, cfg.Ly)
    wij, grad_w = pair_kernels(sep, h)

    # density-contrast symmetric pressure force (Grenier et al. 2009)
    pressure_term = (pressure[i] + pressure[j]) / (rho[i] * rho[j])
    pair_pressure = pressure_term[:, None] * grad_w
    acc = torch.zeros((n, pos.shape[1]), dtype=dt, device=dev)
    acc = acc.index_add(0, i, -mass[j, None] * pair_pressure)
    acc = acc.index_add(0, j, mass[i, None] * pair_pressure)
    return rho, pressure, acc, ratio


# --------------------------------------------------------------------------- #
# Interface gauges
# --------------------------------------------------------------------------- #

def h1_kernel(s: torch.Tensor, h: float) -> torch.Tensor:
    """Normalised 1-D cubic-spline kernel, ``int K ds = 1``, support ``2h``."""
    q = (s.abs() / h).clamp(max=2.0)
    inner = 2.0 / 3.0 - q.square() + 0.5 * q.pow(3)
    outer = (2.0 - q).clamp_min(0.0).pow(3) / 6.0
    return torch.where(q < 1.0, inner, outer) / h


def interface_centroid(pos, volume, is_upper, cfg: KHConfig,
                       n_bins: int | None = None, h_smooth: float | None = None):
    """Vertical centroid ``ybar(x_b)`` of the upper (``rho1``) phase per x column.

    For a layer of near-uniform thickness between ``y_int(x)`` and ``Ly`` the
    centroid is ``(y_int(x) + Ly)/2``, so ``y_int = 2 ybar - Ly``: the interface
    height is read off a volume-weighted first moment.  The x smoothing is a
    kernel regression over the column, whose attenuation of a smooth mode is a
    constant factor removed by the calibration in :func:`run_case`.
    """
    h_s = cfg.h if h_smooth is None else h_smooth
    n_bins = int(round(cfg.Lx / cfg.dx)) if n_bins is None else n_bins
    x_b = (torch.arange(n_bins, dtype=pos.dtype, device=pos.device) + 0.5) \
        * (cfg.Lx / n_bins)
    xj = pos[is_upper, 0]
    yj = pos[is_upper, 1]
    vj = volume[is_upper]
    dxp = xj[None, :] - x_b[:, None]
    dxp = dxp - cfg.Lx * torch.round(dxp / cfg.Lx)
    w = vj[None, :] * h1_kernel(dxp, h_s)
    return (w * yj[None, :]).sum(dim=1) / w.sum(dim=1).clamp_min(1e-300), x_b


def modal_amplitude(pos, volume, is_upper, cfg: KHConfig, scale: float = 1.0,
                    n_bins: int | None = None) -> tuple[float, float]:
    """Amplitude and phase of the interface at ``k``.

    ``eta(x) = 2 (ybar(x) - mean ybar)`` is the interface elevation (mean
    removed, so a volume drift cannot leak in) and the returned amplitude is its
    cosine coefficient ``2 |<eta exp(-i k x)>|`` times ``scale``.
    """
    ybar, x_b = interface_centroid(pos, volume, is_upper, cfg, n_bins=n_bins)
    eta = 2.0 * (ybar - ybar.mean())
    k = cfg.k
    ck = (eta.to(torch.complex128) * torch.exp(
        -1j * k * x_b.to(torch.float64))).mean()
    return float(2.0 * ck.abs()) * scale, float(torch.angle(ck))


# --------------------------------------------------------------------------- #
# Reference values
# --------------------------------------------------------------------------- #

def theory_growth_rate(cfg: KHConfig) -> dict:
    """Linear Kelvin-Helmholtz references for two uniform streams.

    ``sigma`` is the growth rate (imaginary part of ``omega``) and ``omega_r``
    the mean-flow advection (real part).  Both are closed forms of the
    dispersion relation (Drazin & Reid 1981, ch. 3); ``sigma`` is the quantity
    the benchmark gates.
    """
    k = cfg.k
    rho1, rho2 = cfg.rho1, cfg.rho2
    U1, U2 = cfg.U1, cfg.U2
    denom = rho1 + rho2
    sigma = k * math.sqrt(rho1 * rho2) * (U1 - U2) / denom
    omega_r = k * (rho1 * U1 + rho2 * U2) / denom
    # the spec's formula (real part squared): (k dU/2 (rho1-rho2)/denom)^2
    spec_omega = k * (U1 - U2) / 2.0 * (rho1 - rho2) / denom
    return {
        "sigma": sigma,
        "omega_r": omega_r,
        "spec_omega": spec_omega,
        "k": k,
        "atwood": (rho1 - rho2) / denom,
        "sigma_squared": sigma ** 2,
    }


def stable_dt(cfg: KHConfig, max_speed: float) -> float:
    """Acoustic Courant limit (no gravity, no viscosity)."""
    h = cfg.h
    dt_c = cfg.max_courant * h / (cfg.sound_speed + max_speed)
    return cfg.safety_dt * dt_c


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def run_case(cfg: KHConfig, snapshot: bool = True, progress=None) -> dict:
    """Integrate the perturbed two-layer box and fit the growth rate."""
    torch.manual_seed(0)
    state = build_box(cfg, perturb=True)
    pos = state["pos"].clone()
    vel = state["vel"].clone()
    mass, rho0 = state["mass"], state["rho0"]
    is_upper, volume = state["is_upper"], state["volume0"]
    ref = theory_growth_rate(cfg)

    # calibrate the centroid gauge against the known initial amplitude
    a0_raw, _ = modal_amplitude(pos, volume, is_upper, cfg, scale=1.0)
    scale = cfg.amplitude / a0_raw if a0_raw > 0 else 1.0

    times, amps, amps_v, phases, ek, mach = [], [], [], [], [], []
    rho_min, rho_max = [], []

    def sample(t, v, rho=None):
        a, ph = modal_amplitude(pos, volume, is_upper, cfg, scale=scale)
        times.append(t)
        amps.append(a)
        amps_v.append(float((v[is_upper, 1] * volume[is_upper]).sum()
                            / volume[is_upper].sum()))
        phases.append(ph)
        ek.append(0.5 * float((mass * v.square().sum(dim=1)).sum()))
        mach.append(float(v.norm(dim=1).max()) / cfg.sound_speed)
        if rho is not None:
            rho_min.append(float(rho.min()))
            rho_max.append(float(rho.max()))

    pairs = periodic_pairs_2d(pos, 2.0 * cfg.h, cfg.Lx, cfg.Ly)
    ref_state = (number_density_2d(pos, pairs, cfg.h, cfg.Lx, cfg.Ly),
                  torch.ones(pos.shape[0], dtype=pos.dtype, device=pos.device))
    t, dt, steps, pair_age = 0.0, stable_dt(cfg, 0.5), 0, 0
    sample(0.0, vel)
    snap_rho = snap_p = snap_pos = None
    use_rk2 = cfg.time_integrator == "rk2"
    while t < cfg.t_end:
        if use_rk2:
            rho, pressure, acc, ratio = kh_rhs(
                pos, vel, mass, rho0, cfg, pairs, ref_state)
            pos_mid = pos + 0.5 * dt * vel
            vel_mid = vel + 0.5 * dt * acc
            _, _, acc_mid, _ = kh_rhs(
                pos_mid, vel_mid, mass, rho0, cfg, pairs, ref_state)
            vel = vel + dt * acc_mid
            pos = pos + dt * vel_mid
        else:
            rho, pressure, acc, ratio = kh_rhs(
                pos, vel, mass, rho0, cfg, pairs, ref_state)
            vel = vel + dt * acc
            pos = pos + dt * vel
        # periodic wrap in both directions
        pos = torch.remainder(pos, torch.tensor(
            [cfg.Lx, cfg.Ly], dtype=pos.dtype, device=pos.device))
        t += dt
        steps += 1
        pair_age += 1
        speed = float(vel.norm(dim=1).max())
        if pair_age >= cfg.pair_rebuild_every:
            pairs = periodic_pairs_2d(pos, 2.0 * cfg.h, cfg.Lx, cfg.Ly)
            pair_age = 0
        if steps % cfg.output_every == 0:
            sample(t, vel, rho)
            snap_rho, snap_p = rho, pressure
            if snapshot:
                snap_pos = pos.clone()
            if progress is not None and steps % (cfg.output_every * 20) == 0:
                progress(t, amps[-1], speed)
        dt = stable_dt(cfg, speed)

    # Growth-rate fit over the *declared* time window [fit_lo, fit_hi]:
    # the window starts after the acoustic transient (Lx/c0 ~ 0.16 s, so a few
    # crossings settle by ~0.6 s) and ends before the nonlinear roll-up, so the
    # fit measures the linear KH mode.  A least-squares slope of ln(a) vs t.
    import numpy as _np
    _t = _np.asarray(times, dtype=float)
    _a = _np.asarray(amps, dtype=float)
    _mask = (_t >= cfg.fit_lo) & (_t <= cfg.fit_hi) & (_a > 0)
    if _mask.sum() >= 6:
        _slope, _intercept = _np.polyfit(_t[_mask], _np.log(_a[_mask]), 1)
        _pred = _slope * _t[_mask] + _intercept
        _ss_res = float(((_np.log(_a[_mask]) - _pred) ** 2).sum())
        _ss_tot = float(((_np.log(_a[_mask])
                          - _np.log(_a[_mask]).mean()) ** 2).sum())
        fit = {"sigma": float(_slope),
               "r2": 1.0 - _ss_res / max(_ss_tot, 1e-300),
               "n_fit": int(_mask.sum()),
               "t_start": float(_t[_mask][0]), "t_end": float(_t[_mask][-1]),
               "a_start": float(_a[_mask][0]), "a_end": float(_a[_mask][-1]),
               "window": [cfg.fit_lo, cfg.fit_hi], "band_source": "declared"}
    else:
        fit = {"sigma": float("nan"), "r2": float("nan"),
               "n_fit": int(_mask.sum()), "window": [cfg.fit_lo, cfg.fit_hi],
               "band_source": "declared"}
    result = {
        "config": {k: (float(v) if isinstance(v, (int, float)) else str(v))
                   for k, v in cfg.__dict__.items()},
        "derived": {"k": cfg.k, "atwood": cfg.atwood,
                    "dx": cfg.dx, "h": cfg.h, "Lx": cfg.Lx, "Ly": cfg.Ly,
                    "delta0": lattice_kernel_sum(cfg.h, cfg.dx),
                    "particles": int(pos.shape[0]),
                    "steps": steps, "final_dt": dt, "end_time": t,
                    "gauge_scale": scale,
                    "amplitude_t0_raw": a0_raw},
        "reference": ref,
        "fit": fit,
        "sigma_over_theory": (fit["sigma"] / ref["sigma"]
                              if fit.get("n_fit", 0) >= 6 else float("nan")),
        "sigma_over_spec": (fit["sigma"] / ref["spec_omega"]
                            if fit.get("n_fit", 0) >= 6 else float("nan")),
        "max_amplitude": max(amps) if amps else float("nan"),
        "series": {"t": times, "amplitude": amps,
                   "amplitude_velocity": amps_v,
                   "phase": phases, "kinetic_energy": ek, "mach": mach,
                   "rho_min": rho_min, "rho_max": rho_max},
    }
    if snapshot and snap_pos is not None:
        result["fields"] = {
            "pos": snap_pos.tolist(),
            "rho": snap_rho.tolist(),
            "pressure": snap_p.tolist(),
            "rho0": rho0.tolist(),
        }
    return result
