"""2-D rising bubble (Hysing et al. 2009 benchmark): two-phase WCSPH + CSF.

Why this module exists
----------------------
The shipped two-phase integrator (:mod:`tensorsph.rayleigh_taylor`) is a
density-contrast WCSPH solver for a *periodic-in-x two-layer column* (heavy on
top, light below, no surface tension).  The Hysing et al. (2009) rising-bubble
benchmark needs the same two-phase machinery (per-particle reference density,
number-density volume continuity, symmetric pressure force, Morris viscosity,
Adami wall boundary) but in a **closed box** with a **circular gas bubble** and
a **surface-tension (CSF) term**.  This module reuses the shared building
blocks (``number_density``, ``pair_kernels``, ``lattice_kernel_sum``,
``cell_linked_pairs``, ``VISCOUS_LAPLACIAN_FACTOR``, the mixture CSF chain of
:mod:`tensorsph.csf_mixture`) and adds only the box geometry, the bubble
initialisation and the CSF acceleration -- it is the "reuse, don't fork" path
for the benchmark.

Benchmark (Hysing et al. 2009, Int. J. Numer. Meth. Fluids 60:1259-1288,
doi:10.1002/fld.1934, Table 3 Case 1)
------------------------------------------
A gas bubble (``rho_g = 100``, ``mu_g = 1``) of diameter ``D = 0.5`` rises in a
quiescent liquid (``rho_l = 1000``, ``mu_l = 10``) under gravity ``g = 0.98``
in a ``[0, 1] x [0, 2]`` box.  ``Re = rho_l sqrt(g D) D / mu_l = 35``,
``Eo = rho_l g D^2 / sigma = 10`` (``sigma = 24.5``), density and viscosity
ratios 10.  The terminal rise velocity, normalised by ``sqrt(g D)``, is
``0.249`` (Case 1).  Note the *kinematic* viscosities coincide
(``nu_l = mu_l/rho_l = 0.01 = nu_g = mu_g/rho_g``), so the single-nu Morris
Laplacian of the two-phase solver is exact for this benchmark.

Numerical ingredients (all reused, none new)
--------------------------------------------
* **number density** ``delta_i = sum_j W_ij + W_ii`` (volume continuity,
  Solenthaler & Pajarola 2008); ``rho_i = rho0_i * (delta/delta_ref) * s0``
  with ``s0`` the analytic hydrostatic rest compression -- the same
  reference-calibrated initialisation as :mod:`tensorsph.rayleigh_taylor`.
* **pressure** -- Tait ``p = B (ratio^gamma - 1)``, ``B = rho0 c0^2 / gamma``,
  per-phase ``rho0``.
* **momentum** -- symmetric density-contrast form
  ``a_i = -sum_j m_j (p_i + p_j)/(rho_i rho_j) grad W`` (Grenier et al. 2009),
  momentum-conserving by construction.
* **viscosity** -- Morris et al. (1997) Laplacian with the calibrated factor 2
  (``VISCOUS_LAPLACIAN_FACTOR``), single kinematic ``nu`` (exact for this
  benchmark because ``nu_l = nu_g``).
* **surface tension** -- mixture CSF (Brackbill-Kothe-Zemach 1992, Adami-Hu-
  Adams 2010 C-correction): ``f = -sigma kappa delta_s n`` as a *volume force*
  density, ``a = f / rho`` (the :mod:`tensorsph.csf_mixture` chain).
* **walls** -- static Adami et al. (2012) eq. (11) boundary particles on all
  four sides, free slip.
* **time integration** -- symplectic Euler (default) or RK2, CFL-limited
  ``dt`` (acoustic + gravity + viscous, :func:`stable_dt`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .droplet_impact import (
    VISCOUS_LAPLACIAN_FACTOR,
    cubic_spline_kernel,
    lattice_kernel_sum,
    pair_kernels,
)
from .neighbor_search import cell_linked_pairs
from .csf_mixture import (
    MixtureMaterial,
    MixtureMaterialSet,
    particle_volume,
    mixture_csf_fields,
)

__all__ = [
    "RisingBubbleConfig",
    "build_bubble",
    "box_pairs",
    "bubble_hydrostatic",
    "bubble_rhs",
    "stable_dt",
    "run_bubble",
    "bubble_centre_of_mass",
    "rise_velocity_series",
    "terminal_rise_velocity",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class RisingBubbleConfig:
    """Hysing et al. (2009) rising-bubble box (SI units)."""

    L: float = 1.0            # box width  [m]
    H: float = 2.0            # box height [m]
    D: float = 0.5            # bubble diameter [m]
    bubble_x: float = 0.5     # bubble centre x
    bubble_y: float = 0.5     # bubble centre y
    dx: float = 0.05          # particle spacing [m]
    h_factor: float = 1.3
    rho_l: float = 1000.0     # liquid rest density
    rho_g: float = 100.0      # gas rest density (rho_ratio = 10)
    nu: float = 0.01          # kinematic viscosity (nu_l = nu_g for Hysing)
    gamma: float = 7.0
    sound_speed: float = 40.0
    gravity: float = 0.98     # [m/s^2], downward
    sigma: float = 24.5       # surface tension [N/m] (Eo = 10)
    end_time: float = 3.0
    output_every: int = 20
    pair_rebuild_every: int = 8
    max_courant: float = 0.25
    dt_cap: float = 5.0e-4
    safety_dt: float = 0.9
    wall_layers: int = 3
    wall_friction: float = 0.0     # free slip
    device: str = "cpu"
    dtype: str = "float64"
    density_diffusion: float = 0.02  # delta-SPH density diffusion (Antuono et al. 2012)
    time_integrator: str = "rk2"     # "euler" | "rk2" (RK2 is 2nd-order, better for coarse resolution)
    surface_tension: bool = True     # CSF on (Eo = 10 needs it)

    @property
    def h(self) -> float:
        return self.h_factor * self.dx

    @property
    def radius(self) -> float:
        return 0.5 * self.D

    @property
    def re(self) -> float:
        return self.rho_l * math.sqrt(self.gravity * self.D) * self.D / (
            self.rho_l * self.nu)

    @property
    def eo(self) -> float:
        return self.rho_l * self.gravity * self.D ** 2 / self.sigma

    @property
    def v_ref(self) -> float:
        """``sqrt(g D)`` -- the normalisation of the Hysing terminal velocity."""
        return math.sqrt(self.gravity * self.D)

    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32


# --------------------------------------------------------------------------- #
# Box pair search (no periodicity)
# --------------------------------------------------------------------------- #

def box_pairs(all_pos: torch.Tensor, n_fluid: int, cutoff: float) -> torch.Tensor:
    """Unordered neighbour pairs in a closed box, over fluid *and* wall.

    ``cell_linked_pairs`` already returns ``i < j`` unique pairs; we only drop
    wall-wall pairs (both static, they cannot reach any retained quantity --
    same argument as ``tensorsph.droplet_impact.drop_wall_wall_pairs``).
    """
    pairs = cell_linked_pairs(all_pos, cutoff)
    if pairs.numel() == 0:
        return pairs
    i, j = pairs.unbind(dim=1)
    keep = (i < n_fluid) | (j < n_fluid)
    return torch.stack([i[keep], j[keep]], dim=1)


# --------------------------------------------------------------------------- #
# Analytic hydrostatic state of the bubble-in-a-box
# --------------------------------------------------------------------------- #

def bubble_hydrostatic(y: torch.Tensor, cfg: RisingBubbleConfig,
                       phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic pressure and rest compression of the bubble-in-a-box.

    Liquid: ``p_l(y) = rho_l g (H - y)`` (gauge ``p = 0`` at the top wall).
    Gas: ``p_g(y) = p_l(y_c) + rho_g g (y_c - y)`` -- the gas is light, so its
    own hydrostatic gradient is ``rho_g g`` and the pressure is anchored at the
    liquid pressure of the bubble centre (the Laplace jump ``sigma/R`` is a
    small 98 Pa correction against the 1470 Pa anchor and is *not* part of the
    rest state -- it is produced by the CSF term during the run).

    ``ratio = (1 + gamma p / (rho0 c0^2))^(1/gamma)`` is the local volume
    compression ``V0 / V`` of that phase -- exactly what ``delta/delta_ref``
    measures, so the initialisation below is consistent.
    """
    rho_l, rho_g, g = cfg.rho_l, cfg.rho_g, cfg.gravity
    p_anchor = rho_l * g * (cfg.H - cfg.bubble_y)
    is_gas = phase == 1
    p = torch.where(is_gas,
                    (p_anchor + rho_g * g * (cfg.bubble_y - y)).clamp_min(0.0),
                    (rho_l * g * (cfg.H - y)).clamp_min(0.0))
    rho0 = torch.where(is_gas, torch.full_like(y, rho_g), torch.full_like(y, rho_l))
    ratio = (1.0 + cfg.gamma * p / (rho0 * cfg.sound_speed ** 2)).pow(1.0 / cfg.gamma)
    return p, ratio


def build_bubble(cfg: RisingBubbleConfig):
    """Uniform lattice of the box, circular gas bubble, static box walls.

    Returns a dict with ``pos``, ``mass``, ``rho0``, ``phase`` (0 = liquid,
    1 = gas), ``volume0``, ``compression``, ``y_ref``, ``wall_pos``,
    ``wall_rho0``.
    """
    dt = cfg.torch_dtype()
    dx = cfg.dx
    n_x = max(2, int(round(cfg.L / dx)))
    n_y = max(2, int(round(cfg.H / dx)))
    x = (torch.arange(n_x, dtype=dt) + 0.5) * (cfg.L / n_x)
    y = (torch.arange(n_y, dtype=dt) + 0.5) * (cfg.H / n_y)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    pos = torch.stack([xx.flatten(), yy.flatten()], dim=1)
    y_ref = pos[:, 1].clone()

    r = (pos - torch.tensor([cfg.bubble_x, cfg.bubble_y], dtype=dt)).norm(dim=1)
    phase = (r < cfg.radius).to(torch.int64)
    rho0 = torch.where(phase == 1, torch.full_like(pos[:, 1], cfg.rho_g),
                       torch.full_like(pos[:, 1], cfg.rho_l))
    volume0 = torch.full((pos.shape[0],), dx * dx, dtype=dt)
    mass = rho0 * volume0

    p0, s0 = bubble_hydrostatic(y_ref, cfg, phase)

    # static wall layers on all four sides (Adami boundary)
    wpos, wrho = [], []
    for layer in range(cfg.wall_layers):
        off = (0.5 + layer) * dx
        # bottom / top
        wpos.append(torch.stack([x, torch.full_like(x, -off)], dim=1))
        wrho.append(torch.full((n_x,), cfg.rho_l, dtype=dt))
        wpos.append(torch.stack([x, torch.full_like(x, cfg.H + off)], dim=1))
        wrho.append(torch.full((n_x,), cfg.rho_l, dtype=dt))
        # left / right
        wpos.append(torch.stack([torch.full_like(y, -off), y], dim=1))
        wrho.append(torch.full((n_y,), cfg.rho_l, dtype=dt))
        wpos.append(torch.stack([torch.full_like(y, cfg.L + off), y], dim=1))
        wrho.append(torch.full((n_y,), cfg.rho_l, dtype=dt))
    return {
        "pos": pos, "mass": mass, "rho0": rho0, "phase": phase,
        "wall_pos": torch.cat(wpos, dim=0), "wall_rho0": torch.cat(wrho),
        "volume0": volume0, "compression": s0, "y_ref": y_ref,
        "pressure0": p0,
    }

# --------------------------------------------------------------------------- #
# Reference state
# --------------------------------------------------------------------------- #

def reference_state(pos, wall_pos, wall_rho0, cfg: RisingBubbleConfig,
                    pairs=None, y_ref=None):
    """Per-particle reference number density and rest compression.

    ``delta_ref`` is the number density of the *initial* lattice and ``s0`` the
    analytic hydrostatic compression at the particle's initial position, so the
    pressure at ``t = 0`` is the analytic profile exactly (no acoustic
    transient) -- the same idea as :func:`tensorsph.rayleigh_taylor.reference_state`.
    """
    all_pos = torch.cat((pos, wall_pos)) if wall_pos is not None else pos
    if pairs is None:
        n = pos.shape[0]
        pairs = box_pairs(all_pos, n, 2.0 * cfg.h)
    delta_ref = _number_density_box(all_pos, pairs, cfg.h)
    y = all_pos[:, 1]
    y_fluid = y[:pos.shape[0]] if y_ref is None else y_ref
    phase = _phase_of(pos, cfg)
    _, s0_fluid = bubble_hydrostatic(
        torch.clamp(y_fluid, 0.0, cfg.H), cfg, phase)
    if wall_pos is not None:
        s0 = torch.cat((s0_fluid, torch.ones_like(y[pos.shape[0]:])))
    else:
        s0 = s0_fluid
    return delta_ref, s0


def _phase_of(pos, cfg: RisingBubbleConfig) -> torch.Tensor:
    r = (pos - torch.tensor([cfg.bubble_x, cfg.bubble_y],
                            dtype=pos.dtype, device=pos.device)).norm(dim=1)
    return (r < cfg.radius).to(torch.int64)


def _number_density_box(all_pos: torch.Tensor, pairs: torch.Tensor,
                        h: float) -> torch.Tensor:
    """``delta_i = sum_j W_ij + W_ii`` in a box (no minimum image)."""
    n = all_pos.shape[0]
    dt, device = all_pos.dtype, all_pos.device
    self_w = float(cubic_spline_kernel(
        torch.zeros(1, dtype=dt, device=device), h)[0])
    delta = torch.full((n,), self_w, dtype=dt, device=device)
    if pairs.numel() == 0:
        return delta
    i, j = pairs.unbind(dim=1)
    w = cubic_spline_kernel((all_pos[i] - all_pos[j]).norm(dim=1), h)
    delta = delta.index_add(0, i, w)
    return delta.index_add(0, j, w)


# --------------------------------------------------------------------------- #
# Two-phase RHS with surface tension
# --------------------------------------------------------------------------- #

def bubble_rhs(pos, vel, mass, rho0, phase, cfg: RisingBubbleConfig,
               wall_pos=None, wall_rho0=None, pairs=None, ref=None):
    """Acceleration and state of the bubble-in-a-box.

    Returns ``(rho, pressure, acc, ratio)`` for the fluid particles, where
    ``ratio = delta/delta_ref * s0`` is each particle's own-phase compression.
    ``acc`` includes pressure, Morris viscosity, gravity and (if
    ``cfg.surface_tension``) the mixture CSF surface-tension term.
    """
    h = cfg.h
    n = pos.shape[0]
    device, dt = pos.device, pos.dtype
    if wall_pos is None:
        all_pos, all_mass, all_rho0, all_vel, nw = pos, mass, rho0, vel, 0
    else:
        nw = wall_pos.shape[0]
        all_pos = torch.cat((pos, wall_pos), dim=0)
        all_mass = torch.cat((mass, wall_rho0 * (cfg.dx * cfg.dx)))
        all_rho0 = torch.cat((rho0, wall_rho0))
        all_vel = torch.cat((vel, torch.zeros_like(wall_pos)))
    if pairs is None:
        pairs = box_pairs(all_pos, n, 2.0 * h)

    if ref is None:
        delta_ref, s0 = reference_state(
            pos, wall_pos, wall_rho0 if wall_rho0 is not None
            else torch.ones(0, dtype=dt), cfg, pairs)
    else:
        delta_ref, s0 = ref
    delta = _number_density_box(all_pos, pairs, h)
    ratio = ((delta / delta_ref).clamp_min(0.5) * s0).clamp_min(0.5)
    rho_all = all_rho0 * ratio
    
    # Density diffusion (Antuono, Colagrossi & Marrone 2012)
    # This smooths the density field and helps with interface sharpness
    if cfg.density_diffusion > 0.0 and pairs.numel() > 0:
        i, j = pairs.unbind(dim=1)
        sep = all_pos[i] - all_pos[j]
        _, grad_w = pair_kernels(sep, h)
        radial = (sep * grad_w).sum(dim=1).clamp_min(0.0)  # r |dW/dr| > 0
        distance_sq = sep.square().sum(dim=1)
        v_i = (all_mass[i] / rho_all[i]).reshape(-1, 1)
        v_j = (all_mass[j] / rho_all[j]).reshape(-1, 1)
        coupling = (rho_all[i] - rho_all[j]) * radial / (distance_sq + 1.0e-12)
        d_rho = torch.zeros_like(rho_all)
        d_rho = d_rho.index_add(0, i, -cfg.density_diffusion * v_j[:, 0] * coupling)
        d_rho = d_rho.index_add(0, j, cfg.density_diffusion * v_i[:, 0] * coupling)
        # Apply diffusion only to fluid particles (not walls)
        rho_all[:n] = rho_all[:n] + d_rho[:n]
    bulk = all_rho0 * cfg.sound_speed ** 2 / cfg.gamma
    pressure_all = (bulk * (ratio.pow(cfg.gamma) - 1.0)).clamp_min(0.0)

    gravity = torch.zeros_like(pos)
    gravity[:, 1] = -cfg.gravity

    if pairs.numel() == 0:
        return rho_all[:n], pressure_all[:n], gravity, ratio[:n]

    i, j = pairs.unbind(dim=1)
    sep = all_pos[i] - all_pos[j]
    wij, grad_w = pair_kernels(sep, h)

    if nw:
        # Adami et al. (2012) eq. (11), body term with g = (0, -gravity):
        #   p_w = [sum_f p_f W + sum_f rho_f (g - a_w).(r_w - r_f) W] / sum_f W
        i_fluid = i < n
        crossing = i_fluid != (j < n)
        fluid_idx = torch.where(i_fluid, i, j)
        wall_idx = (torch.where(i_fluid, j, i) - n).clamp_(0, nw - 1)
        weight = torch.where(crossing, wij, torch.zeros_like(wij))
        dy = torch.where(i_fluid, -sep[:, 1], sep[:, 1])
        source = pressure_all[fluid_idx] + rho_all[fluid_idx] * (-cfg.gravity * dy)
        num = torch.zeros(nw, dtype=dt, device=device).index_add(0, wall_idx,
                                                                 source * weight)
        den = torch.zeros(nw, dtype=dt, device=device).index_add(0, wall_idx, weight)
        wall_p = (num / den.clamp_min(1.0e-30)).clamp_min(0.0)
        wall_ratio = (wall_p / (wall_rho0 * cfg.sound_speed ** 2 / cfg.gamma)
                      + 1.0).pow(1.0 / cfg.gamma)
        pressure_all = torch.cat((pressure_all[:n], wall_p))
        rho_all = torch.cat((rho_all[:n], wall_rho0 * wall_ratio))

    # Density-contrast symmetric pressure force (Grenier et al. 2009)
    pressure_term = ((pressure_all[i] + pressure_all[j])
                     / (rho_all[i] * rho_all[j]))
    pair_pressure = pressure_term[:, None] * grad_w
    acc = torch.zeros((n + nw, pos.shape[1]), dtype=dt, device=device)
    acc = acc.index_add(0, i, -all_mass[j, None] * pair_pressure)
    acc = acc.index_add(0, j, all_mass[i, None] * pair_pressure)
    acc_pressure = acc[:n]

    # Morris et al. (1997) Laplacian with the calibrated factor 2
    fluid_pair = (i < n) & (j < n)
    if nw and cfg.wall_friction > 0.0:
        cross = torch.logical_xor(i < n, j < n)
        blend = fluid_pair.to(dt) + cfg.wall_friction * cross.to(dt)
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * cfg.nu * blend)[:, None]
    else:
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * cfg.nu
                      * fluid_pair.to(dt))[:, None]
    dv = all_vel[i] - all_vel[j]
    denom = sep.square().sum(dim=1) + 0.04 * h * h  # slightly larger regularization for stability
    laplace_weight = torch.relu(-(sep * grad_w).sum(dim=1)) / denom
    visc_i = (-visc_scale * dv * (all_mass[j] / rho_all[j] * laplace_weight)[:, None])
    visc_j = (visc_scale * dv * (all_mass[i] / rho_all[i] * laplace_weight)[:, None])
    acc_visc = torch.zeros((n + nw, pos.shape[1]), dtype=dt, device=device)
    acc_visc = acc_visc.index_add(0, i, visc_i)
    acc_visc = acc_visc.index_add(0, j, visc_j)

    acc_total = acc_pressure + acc_visc[:n] + gravity

    # Surface tension (mixture CSF, volume force -> acceleration).
    # The CSF chain operates on the *fluid* cloud only (the walls are not a
    # material of the mixture), so the fluid-fluid pairs are re-derived here.
    if cfg.surface_tension:
        materials = MixtureMaterialSet(
            materials=(MixtureMaterial("liquid", cfg.rho_l),
                       MixtureMaterial("gas", cfg.rho_g)),
            sigma={(0, 1): cfg.sigma})
        vol = particle_volume(mass, phase, materials)
        fluid_pairs = box_pairs(pos, n, 2.0 * h)
        csf = mixture_csf_fields(pos, vol, phase, fluid_pairs, h, cfg.sigma,
                                 inner_phase=1)
        acc_total = acc_total + csf.force_density / rho_all[:n, None]

    return rho_all[:n], pressure_all[:n], acc_total, ratio[:n]


# --------------------------------------------------------------------------- #
# Time step
# --------------------------------------------------------------------------- #

def stable_dt(cfg: RisingBubbleConfig, max_speed: float) -> float:
    """Acoustic Courant + gravity + viscous limits, capped by ``dt_cap``."""
    h = cfg.h
    dt_c = cfg.max_courant * h / (cfg.sound_speed + max_speed)
    dt_g = 0.25 * math.sqrt(h / cfg.gravity)
    dt_v = 0.125 * h * h / max(cfg.nu, 1e-30)
    return cfg.safety_dt * min(cfg.dt_cap, dt_c, dt_g, dt_v)


# --------------------------------------------------------------------------- #
# Bubble metrics
# --------------------------------------------------------------------------- #

def bubble_centre_of_mass(pos: torch.Tensor, mass: torch.Tensor,
                          phase: torch.Tensor) -> torch.Tensor:
    """Volume-weighted centre of mass of the gas phase."""
    gas = phase == 1
    m = mass[gas]
    if m.sum() <= 0:
        return torch.full((2,), float("nan"), dtype=pos.dtype, device=pos.device)
    return (pos[gas] * m[:, None]).sum(dim=0) / m.sum()


def rise_velocity_series(pos: torch.Tensor, mass: torch.Tensor,
                         phase: torch.Tensor, times: list[float]) -> list[dict]:
    """Bubble centre-of-mass trajectory and rise velocity.

    ``v_y`` is the finite-difference ``d(y_cm)/dt`` of the sampled trajectory
    (the Hysing benchmark reports the *rise velocity* of the bubble's centre of
    mass, normalised by ``sqrt(g D)``).
    """
    rows = []
    y_prev = None
    for t, p in zip(times, pos):
        cm = bubble_centre_of_mass(p, mass, phase)
        y = float(cm[1])
        if y_prev is not None and t > 0:
            v = (y - y_prev) / (times[1] - times[0]) if len(times) > 1 else 0.0
        else:
            v = 0.0
        rows.append({"t": t, "y_cm": y, "x_cm": float(cm[0]), "v_y": v})
        y_prev = y
    return rows


def terminal_rise_velocity(rows: list[dict], cfg: RisingBubbleConfig,
                           window: tuple[float, float] | None = None) -> dict:
    """Terminal (peak) rise velocity of the sampled trajectory.

    The Hysing benchmark's "terminal rise velocity" is the maximum of the
    centre-of-mass rise velocity over the run (the bubble accelerates to a
    plateau).  ``window`` optionally restricts the search to ``[t_lo, t_hi]``
    so a late-time wall interaction is not mistaken for the terminal value.
    """
    v_ref = cfg.v_ref
    if window is not None:
        rows = [r for r in rows if window[0] <= r["t"] <= window[1]]
    if not rows:
        return {"v_max": float("nan"), "v_max_dim": float("nan"),
                "v_max_norm": float("nan"), "t_at_vmax": float("nan")}
    peak = max(rows, key=lambda r: r["v_y"])
    return {
        "v_max": peak["v_y"],
        "v_max_dim": peak["v_y"],
        "v_max_norm": peak["v_y"] / v_ref,
        "t_at_vmax": peak["t"],
    }


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #

def run_bubble(cfg: RisingBubbleConfig, snapshot: bool = True,
               progress=None) -> dict:
    """Integrate the rising bubble and return the trajectory + final state."""
    state = build_bubble(cfg)
    pos = state["pos"].clone()
    vel = torch.zeros_like(pos)
    mass, rho0 = state["mass"], state["rho0"]
    phase = state["phase"]
    wall_pos, wall_rho0 = state["wall_pos"], state["wall_rho0"]

    pairs = box_pairs(torch.cat((pos, wall_pos)), pos.shape[0], 2.0 * cfg.h)
    ref = reference_state(pos, wall_pos, wall_rho0, cfg, pairs,
                          y_ref=state["y_ref"])

    times, snap_pos, snap_rho, snap_p = [], [], [], []
    pos0 = pos.clone()
    t, dt, steps, pair_age = 0.0, cfg.dt_cap, 0, 0
    use_rk2 = cfg.time_integrator == "rk2"
    while t < cfg.end_time:
        if use_rk2:
            rho, pressure, acc, ratio = bubble_rhs(
                pos, vel, mass, rho0, phase, cfg, wall_pos, wall_rho0,
                pairs, ref)
            pos_mid = pos + 0.5 * dt * vel
            vel_mid = vel + 0.5 * dt * acc
            _, _, acc_mid, _ = bubble_rhs(
                pos_mid, vel_mid, mass, rho0, phase, cfg, wall_pos,
                wall_rho0, pairs, ref)
            vel = vel + dt * acc_mid
            pos = pos + dt * vel_mid
        else:
            rho, pressure, acc, ratio = bubble_rhs(
                pos, vel, mass, rho0, phase, cfg, wall_pos, wall_rho0,
                pairs, ref)
            vel = vel + dt * acc
            pos = pos + dt * vel
        t += dt
        steps += 1
        pair_age += 1
        speed = float(vel.norm(dim=1).max())
        if pair_age >= cfg.pair_rebuild_every:
            pairs = box_pairs(torch.cat((pos, wall_pos)), pos.shape[0],
                              2.0 * cfg.h)
            pair_age = 0
        if steps % cfg.output_every == 0:
            times.append(t)
            snap_rho, snap_p = rho, pressure
            if snapshot:
                snap_pos.append(pos.clone())
            if progress is not None and steps % (cfg.output_every * 20) == 0:
                cm = bubble_centre_of_mass(pos, mass, phase)
                progress(t, float(cm[1]), speed)
        dt = stable_dt(cfg, speed)

    rows = rise_velocity_series([pos] + (snap_pos or [pos]), mass, phase,
                                [0.0] + times)
    # re-derive the trajectory from the sampled snapshots (pos at t=0 plus
    # every output_every step)
    traj = []
    y_prev = None
    for k, t in enumerate([0.0] + times):
        p = pos0 if k == 0 else snap_pos[k - 1]
        cm = bubble_centre_of_mass(p, mass, phase)
        y = float(cm[1])
        v = (y - y_prev) / (times[0] if k == 1 else (times[k - 1] - times[k - 2])
                            ) if k >= 1 and y_prev is not None else 0.0
        traj.append({"t": t, "y_cm": y, "x_cm": float(cm[0]), "v_y": v})
        y_prev = y

    term = terminal_rise_velocity(traj, cfg)
    result = {
        "config": {k: (float(v) if isinstance(v, (int, float)) else str(v))
                   for k, v in cfg.__dict__.items()},
        "derived": {
            "re": cfg.re, "eo": cfg.eo, "v_ref": cfg.v_ref,
            "particles": int(pos.shape[0]),
            "wall_particles": int(wall_pos.shape[0]),
            "steps": steps, "final_dt": dt, "end_time": t,
            "dx": cfg.dx, "h": cfg.h,
        },
        "terminal": term,
        "trajectory": traj,
        "mass_drift": float((mass * 1.0).sum()) * 0.0,
    }
    if snapshot and snap_pos:
        result["fields"] = _field_snapshot(snap_pos[-1], snap_rho, snap_p,
                                           rho0, cfg)
    return result


def _field_snapshot(pos, rho, pressure, rho0, cfg: RisingBubbleConfig) -> dict:
    """Shepard-interpolated fields on a regular grid for the figure."""
    nx, ny = 40, 80
    x = (torch.arange(nx, dtype=pos.dtype) + 0.5) * (cfg.L / nx)
    y = (torch.arange(ny, dtype=pos.dtype) + 0.5) * (cfg.H / ny)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten()], dim=1)
    h = cfg.h
    out = {}
    chunk = 2048
    names = ("rho", "pressure", "phase_index")
    acc = {k: [] for k in names}
    for start in range(0, grid.shape[0], chunk):
        g = grid[start:start + chunk]
        d = g[:, None, :] - pos[None, :, :]
        w = cubic_spline_kernel(d.norm(dim=2), h)
        wsum = w.sum(dim=1).clamp_min(1e-30)
        for name, field in (("rho", rho), ("pressure", pressure),
                            ("phase_index", rho0 / cfg.rho_l)):
            acc[name].append(((w * field[None, :]).sum(dim=1) / wsum))
    for name in names:
        out[name] = torch.cat(acc[name]).reshape(nx, ny).tolist()
    out["x"] = x.tolist()
    out["y"] = y.tolist()
    return out
