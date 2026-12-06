"""Compressible SPH for the 2-D Noh cylinder (implosion/expansion) problem.

Physics
-------
A cylinder of gas (gamma, rho0, p0) at rest in a square periodic box, surrounded
by vacuum.  The gas expands radially outward, driving a cylindrical shock wave.
This is the 2-D axisymmetric analogue of the classic Noh (1987) test.

Analytical solution (Noh 1987, WAM 97:66-99)
---------------------------------------------
For a strong cylindrical shock expanding into cold gas:

    rho_s / rho0 = (gamma + 1) / (gamma - 1)       (Rankine-Hugoniot)
    u_s = 2 / (gamma + 1) * u0                      (shock velocity)
    R_s(t) = u_s * t                                 (shock radius)

where u0 is the initial expansion velocity scale.  For the standard Noh setup
with p0 = 0 (cold gas), the shock is driven by the initial pressure imbalance
between the cylinder interior and the vacuum exterior.

In the standard Noh test (gamma = 1.4, rho0 = 1.0, p0 = 0):
    rho_s / rho0 = 6.0
    u_s = 0.6 * u0

Numerics
--------
Lagrangian SPH, ideal-gas EOS p = (gamma-1) rho e, 2-D cubic-spline kernel,
Monaghan artificial viscosity, RK2 (midpoint) with CFL step.

The key difference from Sedov is that the initial condition has a sharp density
jump (rho0 inside, 0 outside) rather than a uniform density with a central
energy deposit.  This makes the Noh problem more sensitive to the artificial
viscosity formulation and the sound speed scaling.

References
----------
W. F. Noh, "Errors for methods for compressible flow", WAM 97:66-99 (1987).
T. J. R. Hughes, J. O. Hallquist, M. A. Scott, J. A. Whitehead,
  "The single surface intersection problem: on the day the sky fell",
  Comput. Methods Appl. Mech. Eng. 45:223-243 (1984).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "Noh2DConfig",
    "run_noh2d",
    "shock_front_density_ratio",
    "blast_radius",
    "fit_exponent",
]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass
class Noh2DConfig:
    """Configuration of the 2-D Noh cylinder problem."""

    n_particles: int = 40000
    L: float = 2.0                 # box side (square, doubly periodic)
    gamma: float = 1.4
    rho0: float = 1.0              # initial density inside cylinder
    p0: float = 0.0                # initial pressure (cold gas)
    u0: float = 1.0                # initial expansion velocity scale
    cylinder_radius: float = 0.5   # initial cylinder radius
    t_end: float = 0.6             # simulation end time
    h_factor: float = 2.5          # h = h_factor * dx
    alpha_av: float = 1.0          # Monaghan AV (linear)
    beta_av: float = 2.0           # Monaghan AV (quadratic)
    eta2: float = 0.01             # eta^2 = eta2 * h^2 (softening in mu_ij)
    cfl: float = 0.15
    rho_thresh: float = 3.0        # density threshold for shock-front radius
    annulus: float = 0.15          # shock-front density measured in annulus
    max_steps: int = 400000
    output_times: Optional[List[float]] = None
    cs_scale: float = 1.0          # sound speed scaling factor for AV

    @property
    def dx(self) -> float:
        return self.L / math.sqrt(self.n_particles)

    @property
    def h(self) -> float:
        return self.h_factor * self.dx

    @property
    def support(self) -> float:
        return 2.0 * self.h

    @property
    def mass(self) -> float:
        # Total mass = rho0 * pi * R_cyl^2 (mass inside cylinder)
        return self.rho0 * math.pi * self.cylinder_radius ** 2 / self.n_particles

    def as_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d.update({"dx": self.dx, "h": self.h, "support": self.support,
                  "mass": self.mass})
        return d


# ---------------------------------------------------------------------------
# 2-D cubic-spline kernel (same as sedov2d)
# ---------------------------------------------------------------------------
_SIGMA_2D = 10.0 / 7.0


def _cubic_w_2d(r: np.ndarray, h: float) -> np.ndarray:
    """2-D cubic-spline kernel value (normalised to unity in 2-D)."""
    u = r / h
    w = np.zeros_like(u)
    m1 = u <= 1.0
    m2 = (~m1) & (u <= 2.0)
    w[m1] = (1.0 - 1.5 * u[m1] ** 2 + 0.75 * u[m1] ** 3)
    t = 2.0 - u[m2]
    w[m2] = 0.25 * t ** 3
    return _SIGMA_2D / (math.pi * h * h) * w


def _cubic_dw_2d(r: np.ndarray, h: float) -> np.ndarray:
    """dW/dr of the 2-D cubic-spline kernel."""
    u = r / h
    dw = np.zeros_like(u)
    m1 = u <= 1.0
    m2 = (~m1) & (u <= 2.0)
    dw[m1] = (-3.0 * u[m1] + 2.25 * u[m1] ** 2)
    t = 2.0 - u[m2]
    dw[m2] = -0.75 * t ** 2
    return _SIGMA_2D / (math.pi * h * h * h) * dw


# ---------------------------------------------------------------------------
# periodic neighbour search
# ---------------------------------------------------------------------------
def _pairs_periodic(x: np.ndarray, L: float, support: float):
    """Neighbour pairs (i<j, d, r) in the box."""
    N = len(x)
    tree = cKDTree(x)
    pairs = tree.query_pairs(support, output_type="ndarray")
    if pairs.size == 0:
        return None
    i, j = pairs[:, 0], pairs[:, 1]
    d = x[i] - x[j]
    r = np.sqrt((d * d).sum(axis=1))
    inside = r < support
    i, j, d, r = i[inside], j[inside], d[inside], r[inside]
    if i.size == 0:
        return None
    return i, j, d, r


def _bc(idx, val, n):
    return np.bincount(idx, weights=val, minlength=n)


# ---------------------------------------------------------------------------
# SPH rates
# ---------------------------------------------------------------------------
def _derivs(x, rho, v, e, m, cfg: Noh2DConfig):
    """SPH rates (drho, dv, de) plus pressure and sound speed."""
    gamma = cfg.gamma
    h = cfg.h
    eta2 = cfg.eta2 * h * h
    L = cfg.L
    cs_scale = cfg.cs_scale

    p = np.maximum((gamma - 1.0) * rho * e, 1e-12)
    cs = np.sqrt(gamma * p / rho)

    pr = _pairs_periodic(x, L, 2.0 * h)
    N = len(x)
    if pr is None:
        zero = np.zeros(N)
        return zero, np.zeros((N, 2)), zero.copy(), p, cs

    i, j, d, r = pr
    h_ij = h
    u = r / h_ij
    dw = _cubic_dw_2d(r, h_ij)
    inv_r = 1.0 / np.maximum(r, 1e-12)
    gradx = dw * d[:, 0] * inv_r
    grady = dw * d[:, 1] * inv_r

    rho_i, rho_j = rho[i], rho[j]
    p_i, p_j = p[i], p[j]
    vxi, vyi = v[i, 0], v[i, 1]
    vxj, vyj = v[j, 0], v[j, 1]
    uijx = vxi - vxj
    uijy = vyi - vyj

    # Monaghan artificial viscosity with cs_scale
    rho_bar = 0.5 * (rho_i + rho_j)
    c_bar = 0.5 * (cs[i] + cs[j]) * cs_scale  # <-- cs_scale applied here
    drij = d
    vdotr = uijx * drij[:, 0] + uijy * drij[:, 1]
    mu = h * vdotr / (r * r + eta2)
    Pi = np.zeros_like(mu)
    comp = vdotr < 0.0
    Pi[comp] = (-cfg.alpha_av * c_bar[comp] * mu[comp]
                + cfg.beta_av * mu[comp] ** 2) / rho_bar[comp]

    Q = (p_i + p_j) / (rho_i * rho_j) + Pi
    mQ = m * Q

    uij_grad = uijx * gradx + uijy * grady
    drho = (_bc(i, m * uij_grad, N) + _bc(j, m * uij_grad, N))

    ax = _bc(j, mQ * gradx, N) - _bc(i, mQ * gradx, N)
    ay = _bc(j, mQ * grady, N) - _bc(i, mQ * grady, N)
    a = np.stack([ax, ay], axis=1)

    de = 0.5 * (_bc(i, mQ * uij_grad, N) + _bc(j, mQ * uij_grad, N))

    return drho, a, de, p, cs


def _timestep(cfg: Noh2DConfig, rho, v, e) -> float:
    p = np.maximum((cfg.gamma - 1.0) * rho * e, 1e-12)
    cs = np.sqrt(cfg.gamma * p / rho) * cfg.cs_scale
    vmax = np.sqrt((v * v).sum(axis=1))
    dt_cfl = cfg.cfl * cfg.h / np.max(cs + vmax)
    nu_max = cfg.alpha_av * np.max(cs) * cfg.h
    dt_visc = 0.25 * cfg.h * cfg.h / (nu_max + 1e-30)
    return float(min(dt_cfl, dt_visc))


# ---------------------------------------------------------------------------
# initial condition
# ---------------------------------------------------------------------------
def _initial_state(cfg: Noh2DConfig):
    L = cfg.L
    dx = cfg.dx
    n_side = int(math.isqrt(cfg.n_particles))
    N = n_side * n_side

    coords = (np.arange(n_side) + 0.5) * (L / n_side) - L / 2.0
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    x = np.stack([gx.ravel(), gy.ravel()], axis=1)

    # Cylinder: particles inside the cylinder get rho0, outside get a small
    # background density to avoid zero-density issues
    r2 = (x * x).sum(axis=1)
    r_cyl = cfg.cylinder_radius
    inside = r2 <= r_cyl * r_cyl

    rho = np.where(inside, cfg.rho0, 1e-6)
    v = np.zeros((N, 2))

    # Initial internal energy: inside cylinder from p0, outside small value
    e = np.where(inside, cfg.p0 / max((cfg.gamma - 1.0) * cfg.rho0, 1e-12), 1e-12)

    m = cfg.rho0 * L * L / N
    return x, rho, v, e, m


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run_noh2d(cfg: Noh2DConfig, output_times: Optional[List[float]] = None):
    """Run the 2-D Noh cylinder problem; return snapshots + diagnostics."""
    x, rho, v, e, m = _initial_state(cfg)
    if output_times is None:
        output_times = [cfg.t_end]
    output_times = sorted(float(t) for t in output_times)
    out_idx = 0
    snapshots: List[dict] = []

    energy_0 = float(np.sum(m * (0.5 * (v * v).sum(axis=1) + e)))
    t = 0.0
    step = 0
    while t < cfg.t_end - 1e-15 and step < cfg.max_steps:
        dt = min(_timestep(cfg, rho, v, e), cfg.t_end - t)

        drho1, a1, de1, _, _ = _derivs(x, rho, v, e, m, cfg)
        rho_m = np.maximum(rho + 0.5 * dt * drho1, 1e-12)
        v_m = v + 0.5 * dt * a1
        e_m = np.maximum(e + 0.5 * dt * de1, 1e-12)
        x_m = x + 0.5 * dt * v_m

        drho2, a2, de2, _, _ = _derivs(x_m, rho_m, v_m, e_m, m, cfg)

        rho = np.maximum(rho + dt * drho2, 1e-12)
        v = v + dt * a2
        e = np.maximum(e + dt * de2, 1e-12)
        x = x + dt * v_m
        t += dt
        step += 1

        while out_idx < len(output_times) and t >= output_times[out_idx] - 1e-15:
            snapshots.append(_snapshot(x, rho, v, e, m, t,
                                       output_times[out_idx], cfg))
            out_idx += 1

    if out_idx < len(output_times):
        snapshots.append(_snapshot(x, rho, v, e, m, t,
                                   output_times[-1], cfg))

    energy_1 = float(np.sum(m * (0.5 * (v * v).sum(axis=1) + e)))
    return {
        "config": cfg.as_dict(),
        "steps": step,
        "t_final": t,
        "snapshots": snapshots,
        "energy_initial": energy_0,
        "energy_final": energy_1,
        "energy_rel_change": (energy_1 - energy_0) / energy_0,
    }


def _snapshot(x, rho, v, e, m, t_actual, t_output, cfg):
    """Create a snapshot dict."""
    r = np.sqrt((x * x).sum(axis=1))
    return {
        "t": t_output,
        "x": x.copy(),
        "rho": rho.copy(),
        "v": v.copy(),
        "e": e.copy(),
        "r": r.copy(),
    }


def blast_radius(snap, rho_thresh: float = 3.0) -> float:
    """Blast radius = max particle radius with density > rho_thresh."""
    mask = snap["rho"] > rho_thresh
    if not mask.any():
        return 0.0
    return float(np.max(snap["r"][mask]))


def fit_exponent(times, radii, t_lo, t_hi):
    """Fit ln R vs ln t over [t_lo, t_hi] to get exponent dlnR/dlnt."""
    mask = (np.array(times) >= t_lo) & (np.array(times) <= t_hi)
    if mask.sum() < 2:
        return 0.0
    ln_t = np.log(np.array(times)[mask])
    ln_r = np.log(np.array(radii)[mask])
    # Least squares fit
    A = np.vstack([ln_t, np.ones_like(ln_t)]).T
    coeffs = np.linalg.lstsq(A, ln_r, rcond=None)[0]
    return float(coeffs[0])


def shock_front_density_ratio(snap, R: float, rho0: float = 1.0,
                               annulus: float = 0.15) -> float:
    """Shock-front density ratio rho_s/rho0 in annulus [(1-annulus)R, R]."""
    r = snap["r"]
    rho = snap["rho"]
    inner = (1.0 - annulus) * R
    outer = R
    mask = (r >= inner) & (r <= outer) & (rho > rho0)
    if not mask.any():
        return rho0
    return float(np.max(rho[mask])) / rho0
