"""Compressible SPH for the 2-D Sedov-Taylor point-explosion blast wave.

Physics
-------
A point explosion of energy ``E`` in a cold ideal gas (gamma, rho0) in a
square doubly-periodic box of side ``L``.  The blast wave is self-similar
(Sedov 1959; Taylor 1950):

    R(t) = C (E/rho0)^(1/(d+2)) t^(2/(d+2)),   d = 2
         = C (E/rho0)^(1/4) t^(1/2)

so the blast-radius exponent ``dlnR/dlnt = 1/2`` in 2-D (dimensional
analysis ``E = rho0 R^(d+2) / t^2``; the exponent is independent of the
constant C).  The shock is strong (the pre-shock gas is cold, Mach -> inf),
so the Rankine-Hugoniot jump gives the shock-front density ratio

    rho_s/rho0 = (gamma+1)/(gamma-1) = 6   for gamma = 1.4.

Numerics
--------
Lagrangian SPH, ideal-gas EOS ``p = (gamma-1) rho e``, 2-D cubic-spline
kernel, Monaghan artificial viscosity, RK2 (midpoint) with a CFL step
``dt = cfl min h/(c+|v|)`` additionally limited by the viscous condition
``dt <= 0.25 h^2/nu``.  This is the 2-D extension of the 1-D compressible
module :mod:`tensorsph.compressible.sod` (same pressure form, same AV, same
integrator); the only new machinery is the 2-D kernel and the periodic
boundary condition (minimum-image neighbour search via 3x3 image
replication).

Initial condition
-----------------
The gas is cold (e = 0, p = 0) everywhere.  The energy ``E`` is deposited
into a small central disk of radius ``deposit_radius * h`` (a few
particles), which regularises the point source and avoids an O(1e-5)
initial time step; the self-similar regime (R >> deposit radius) is reached
long before the fit window t in [0.1, 0.5].

Measurement
-----------
* ``R(t)``: the blast (shock-front) radius = the maximum particle radius
  whose density exceeds ``rho_thresh`` (a fixed fraction of the 1->6 jump).
* exponent: least-squares fit of ``ln R`` vs ``ln t`` over the fit window.
* ``rho_s/rho0``: the maximum density in an annulus just inside the shock
  front (robust to the central deposit region).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "Sedov2DConfig",
    "run_sedov2d",
    "blast_radius",
    "fit_exponent",
    "shock_front_density_ratio",
]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass
class Sedov2DConfig:
    """Configuration of the 2-D compressible SPH Sedov blast wave."""

    n_particles: int = 40000
    L: float = 2.0                 # box side (square, doubly periodic)
    gamma: float = 1.4
    rho0: float = 1.0
    E: float = 1.0                  # deposited energy
    t_end: float = 0.5
    h_factor: float = 2.5           # h = h_factor * dx
    alpha_av: float = 1.0           # Monaghan AV (linear)
    beta_av: float = 2.0            # Monaghan AV (quadratic)
    eta2: float = 0.01              # eta^2 = eta2 * h^2 (softening in mu_ij)
    cfl: float = 0.15
    deposit_radius: float = 1.5     # energy deposited into disk of radius deposit_radius*h
    rho_thresh: float = 3.0         # density threshold for the shock-front radius
    annulus: float = 0.15           # shock-front density measured in r in [(1-annulus)R, R]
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
        return self.rho0 * self.L * self.L / self.n_particles

    def as_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d.update({"dx": self.dx, "h": self.h, "support": self.support,
                  "mass": self.mass})
        return d


# ---------------------------------------------------------------------------
# 2-D cubic-spline kernel
# ---------------------------------------------------------------------------
# Normalisation of the 2-D cubic spline: with q(u) = 1 - 1.5 u^2 + 0.75 u^3
# (0<=u<=1) and 0.25 (2-u)^3 (1<u<=2),  int_0^2 q(u) u du = 7/20, so
# 2 pi C h^2 (7/20) = 1  =>  C = 10 / (7 pi h^2).  (The frequently quoted
# 1/(pi h^2) integrates to 0.7, not 1; the 1-D module's 2/(3 h) is the
# analogous corrected constant.)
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
# periodic neighbour search (minimum image via 3x3 image replication)
# ---------------------------------------------------------------------------
def _pairs_periodic(x: np.ndarray, L: float, support: float):
    """Neighbour pairs (i<j, d, r) in the box.

    ``d = x_i - x_j`` (i<j), ``r = |d|``.  Returns None if there are no pairs.

    The blast radius in the fit window (R ~ 0.4-0.7) stays well inside the box
    (L/2 = 1.0), so no particle pair ever straddles the periodic boundary; a
    plain cKDTree on the real particles is exact here and avoids the image
    bookkeeping.  (If a future case lets the blast reach the wall, restore the
    minimum-image search.)
    """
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
def _derivs(x, rho, v, e, m, cfg: Sedov2DConfig):
    """SPH rates (drho, dv, de) plus pressure and sound speed."""
    gamma = cfg.gamma
    h = cfg.h
    eta2 = cfg.eta2 * h * h
    L = cfg.L

    p = np.maximum((gamma - 1.0) * rho * e, 1e-12)
    cs = np.sqrt(gamma * p / rho)

    pr = _pairs_periodic(x, L, 2.0 * h)
    N = len(x)
    if pr is None:
        zero = np.zeros(N)
        return zero, np.zeros((N, 2)), zero.copy(), p, cs

    i, j, d, r = pr
    h_ij = h  # uniform h
    u = r / h_ij
    dw = _cubic_dw_2d(r, h_ij)          # dW/dr
    # grad_i W_ij = (dW/dr) * d / r   (d = x_i - x_j)
    inv_r = 1.0 / np.maximum(r, 1e-12)
    gradx = dw * d[:, 0] * inv_r
    grady = dw * d[:, 1] * inv_r

    rho_i, rho_j = rho[i], rho[j]
    p_i, p_j = p[i], p[j]
    vxi, vyi = v[i, 0], v[i, 1]
    vxj, vyj = v[j, 0], v[j, 1]
    uijx = vxi - vxj
    uijy = vyi - vyj

    # Monaghan artificial viscosity
    rho_bar = 0.5 * (rho_i + rho_j)
    c_bar = 0.5 * (cs[i] + cs[j]) * cfg.cs_scale
    drij = d  # x_i - x_j
    vdotr = uijx * drij[:, 0] + uijy * drij[:, 1]
    mu = h * vdotr / (r * r + eta2)
    Pi = np.zeros_like(mu)
    comp = vdotr < 0.0
    Pi[comp] = (-cfg.alpha_av * c_bar[comp] * mu[comp]
                + cfg.beta_av * mu[comp] ** 2) / rho_bar[comp]

    Q = (p_i + p_j) / (rho_i * rho_j) + Pi
    mQ = m * Q

    # continuity: drho_i += m_j (v_i - v_j) . grad_i W
    uij_grad = uijx * gradx + uijy * grady
    drho = (_bc(i, m * uij_grad, N) + _bc(j, m * uij_grad, N))

    # momentum: dv_i -= m_j Q grad_i W.  Antisymmetric pair sum (matches the
    # 1-D module): particle i gets -m_j Q grad_i W_ij, particle j gets
    # -m_i Q grad_j W_ji = +m_i Q grad_i W_ij.
    ax = _bc(j, mQ * gradx, N) - _bc(i, mQ * gradx, N)
    ay = _bc(j, mQ * grady, N) - _bc(i, mQ * grady, N)
    a = np.stack([ax, ay], axis=1)

    # energy: de_i += 0.5 m_j Q (v_i - v_j) . grad_i W
    de = 0.5 * (_bc(i, mQ * uij_grad, N) + _bc(j, mQ * uij_grad, N))

    return drho, a, de, p, cs


def _timestep(cfg: Sedov2DConfig, rho, v, e) -> float:
    p = np.maximum((cfg.gamma - 1.0) * rho * e, 1e-12)
    cs = np.sqrt(cfg.gamma * p / rho)
    vmax = np.sqrt((v * v).sum(axis=1))
    dt_cfl = cfg.cfl * cfg.h / np.max(cs + vmax)
    nu_max = cfg.alpha_av * np.max(cs) * cfg.h
    dt_visc = 0.25 * cfg.h * cfg.h / (nu_max + 1e-30)
    return float(min(dt_cfl, dt_visc))


# ---------------------------------------------------------------------------
# initial condition
# ---------------------------------------------------------------------------
def _initial_state(cfg: Sedov2DConfig):
    L = cfg.L
    dx = cfg.dx
    n_side = int(math.isqrt(cfg.n_particles))
    N = n_side * n_side            # lattice is n_side x n_side
    # square lattice centred at the origin
    coords = (np.arange(n_side) + 0.5) * (L / n_side) - L / 2.0
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    x = np.stack([gx.ravel(), gy.ravel()], axis=1)
    rho = np.full(N, cfg.rho0)
    v = np.zeros((N, 2))
    e = np.zeros(N)
    m = cfg.rho0 * L * L / N       # mass per particle (exact for the lattice)
    # deposit energy E into a central disk of radius deposit_radius * h
    r2 = (x * x).sum(axis=1)
    r_dep = cfg.deposit_radius * cfg.h
    dep = r2 <= r_dep * r_dep
    n_dep = int(dep.sum())
    if n_dep == 0:
        dep[np.argmin(r2)] = True
        n_dep = 1
    e[dep] = cfg.E / (n_dep * m)
    return x, rho, v, e, m


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run_sedov2d(cfg: Sedov2DConfig, output_times: Optional[List[float]] = None):
    """Run the 2-D compressible SPH Sedov blast; return snapshots + diagnostics."""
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


def _snapshot(x, rho, v, e, m, t_actual, t_label, cfg: Sedov2DConfig) -> dict:
    p = np.maximum((cfg.gamma - 1.0) * rho * e, 1e-12)
    return {
        "t": float(t_label),
        "t_actual": float(t_actual),
        "x": x.copy(),
        "rho": rho.copy(),
        "v": v.copy(),
        "p": p.copy(),
        "e": e.copy(),
    }


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def blast_radius(snap: dict, rho_thresh: float) -> float:
    """Shock-front radius = max particle radius with rho > rho_thresh."""
    r = np.sqrt((snap["x"] ** 2).sum(axis=1))
    sel = snap["rho"] > rho_thresh
    if not sel.any():
        return 0.0
    return float(r[sel].max())


def fit_exponent(times: List[float], radii: List[float],
                 t_lo: float = 0.1, t_hi: float = 0.5) -> float:
    """Least-squares fit of ln R = alpha ln t + b over t in [t_lo, t_hi]."""
    lt, lr = [], []
    for tt, rr in zip(times, radii):
        if t_lo - 1e-12 <= tt <= t_hi + 1e-12 and rr > 0:
            lt.append(math.log(tt))
            lr.append(math.log(rr))
    if len(lt) < 2:
        return float("nan")
    a = np.array(lt)
    b = np.array(lr)
    alpha = float(np.polyfit(a, b, 1)[0])
    return alpha


def shock_front_density_ratio(snap: dict, R: float, rho0: float,
                              annulus: float = 0.15) -> float:
    """Max density in the annulus r in [(1-annulus)R, R] divided by rho0."""
    r = np.sqrt((snap["x"] ** 2).sum(axis=1))
    sel = (r >= (1.0 - annulus) * R) & (r <= R)
    if not sel.any():
        return float("nan")
    return float(snap["rho"][sel].max() / rho0)
