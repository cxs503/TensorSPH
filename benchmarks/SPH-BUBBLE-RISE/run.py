"""SPH-BUBBLE-RISE: 2-D single-bubble rise in a quiescent liquid.

Physics
-------
A single gas bubble of radius ``R = 1 mm`` rises in a quiescent liquid
(``rho_l = 1000 kg/m^3``, ``mu_l = 1e-3 Pa s``) under gravity
``g = 9.81 m/s^2``.  The terminal rise velocity is the canonical
correctness target for a bubble-dynamics benchmark.

Reference
---------
Zaidi, S. & Jones, D. W. (1995), "The rise of a bubble in a quiescent
liquid", J. Fluid Mech. 287:1-20.  For ``R = 1 mm`` the terminal
velocity is ``U_t ~ 0.128 m/s`` (intermediate regime, ``C_d ~ 0.4``).

Method
------
Two-phase weakly-compressible SPH (WCSPH) with:
* Per-particle reference density (density-contrast formulation).
* Symmetric pressure force (momentum-conserving).
* Morris viscous Laplacian.
* Mixture-material CSF surface tension (``tensorsph.csf_mixture``).
* Static wall layers (free slip) on all four sides.

The simulation runs for a short time (``t_end = 0.01 s`` by default) to
let the bubble reach terminal velocity, then measures the late-time
centroid velocity of the gas phase.

Usage
-----
    PYTHONPATH=src:. python benchmarks/SPH-BUBBLE-RISE/run.py \
        --R-over-dx 10 --t-end 0.01 --out benchmarks/SPH-BUBBLE-RISE/out
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from tensorsph.droplet_impact import (
    VISCOUS_LAPLACIAN_FACTOR,
    cubic_spline_kernel,
    lattice_kernel_sum,
    pair_kernels,
)
from tensorsph.neighbor_search import cell_linked_pairs


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class BubbleConfig:
    """Single-bubble rise in a bounded box."""

    def __init__(
        self,
        R: float = 0.001,
        g: float = 9.81,
        mu_l: float = 1.0e-3,
        rho_g: float = 1.2,
        rho_l: float = 1000.0,
        sigma: float = 0.072,
        bubble_y0: float = 0.1,
        Lx: float = 0.1,
        Ly: float = 0.5,
        R_over_dx: float = 10.0,
        h_factor: float = 1.3,
        gamma: float = 7.0,
        sound_speed: float = 30.0,
        t_end: float = 0.01,
        wall_layers: int = 3,
        max_courant: float = 0.25,
        dt_cap: float = 1.0e-5,
        safety_dt: float = 0.9,
        pair_rebuild_every: int = 8,
        output_every: int = 50,
        device: str = "cpu",
        dtype: str = "float64",
    ):
        self.R = R
        self.g = g
        self.mu_l = mu_l
        self.rho_g = rho_g
        self.rho_l = rho_l
        self.sigma = sigma
        self.bubble_y0 = bubble_y0
        self.Lx = Lx
        self.Ly = Ly
        self.R_over_dx = R_over_dx
        self.h_factor = h_factor
        self.gamma = gamma
        self.sound_speed = sound_speed
        self.t_end = t_end
        self.wall_layers = wall_layers
        self.max_courant = max_courant
        self.dt_cap = dt_cap
        self.safety_dt = safety_dt
        self.pair_rebuild_every = pair_rebuild_every
        self.output_every = output_every
        self.device = device
        self.dtype = dtype
        self.use_st = True

        self.dx = R / R_over_dx
        self.h = h_factor * self.dx

    @property
    def nu_l(self) -> float:
        return self.mu_l / self.rho_l

    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32


# --------------------------------------------------------------------------- #
# Initialisation
# --------------------------------------------------------------------------- #

def build_bubble(cfg: BubbleConfig) -> dict:
    """Liquid lattice + gas bubble + static wall layers.

    Returns a dict with ``pos``, ``mass``, ``rho0``, ``phase`` (0 = liquid,
    1 = gas), ``wall_pos``, ``wall_rho0``, ``wall_phase``, ``volume0``.
    """
    dt = cfg.torch_dtype()
    dev = torch.device(cfg.device)
    dx = cfg.dx
    Lx, Ly = cfg.Lx, cfg.Ly

    n_x = max(2, int(round(Lx / dx)))
    n_y = max(2, int(round(Ly / dx)))
    x = (torch.arange(n_x, dtype=dt, device=dev) + 0.5) * (Lx / n_x)
    y = (torch.arange(n_y, dtype=dt, device=dev) + 0.5) * (Ly / n_y)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    pos = torch.stack([xx.flatten(), yy.flatten()], dim=1)

    # Phase label: 1 = gas (inside the bubble), 0 = liquid.
    cx, cy = 0.5 * Lx, cfg.bubble_y0
    r = torch.linalg.vector_norm(pos - torch.tensor([cx, cy], dtype=dt, device=dev), dim=1)
    phase = (r <= cfg.R).long()

    rho0 = torch.where(phase == 1,
                       torch.full_like(pos[:, 0], cfg.rho_g),
                       torch.full_like(pos[:, 0], cfg.rho_l))
    volume0 = torch.full((pos.shape[0],), dx * dx, dtype=dt, device=dev)
    mass = rho0 * volume0

    # Hydrostatic compression: p(y) = rho_l * g * (Ly - y) for the liquid.
    # ratio = (1 + gamma * p / (rho0 * c0^2))^(1/gamma).
    y_fluid = pos[:, 1]
    p_hydro = (cfg.rho_l * cfg.g * (cfg.Ly - y_fluid)).clamp_min(0.0)
    # For the gas, the pressure is the same (interface pressure), but the
    # compression is larger (since rho_g << rho_l).
    ratio = (1.0 + cfg.gamma * p_hydro / (rho0 * cfg.sound_speed ** 2)).pow(1.0 / cfg.gamma)
    # Compress the lattice vertically: dy = dx / ratio.
    # (Simplified: just store the ratio for the reference state.)

    # Wall layers (free slip).
    wpos, wrho, wphase = [], [], []
    for layer in range(cfg.wall_layers):
        off = (0.5 + layer) * dx
        # Bottom wall (y = -off).
        wpos.append(torch.stack([x, torch.full_like(x, -off)], dim=1))
        wrho.append(torch.full((n_x,), cfg.rho_l, dtype=dt, device=dev))
        wphase.append(torch.zeros(n_x, dtype=torch.long, device=dev))
        # Top wall (y = Ly + off).
        wpos.append(torch.stack([x, torch.full_like(x, Ly + off)], dim=1))
        wrho.append(torch.full((n_x,), cfg.rho_l, dtype=dt, device=dev))
        wphase.append(torch.zeros(n_x, dtype=torch.long, device=dev))
        # Left wall (x = -off).
        wpos.append(torch.stack([torch.full_like(y, -off), y], dim=1))
        wrho.append(torch.full((n_y,), cfg.rho_l, dtype=dt, device=dev))
        wphase.append(torch.zeros(n_y, dtype=torch.long, device=dev))
        # Right wall (x = Lx + off).
        wpos.append(torch.stack([torch.full_like(y, Lx + off), y], dim=1))
        wrho.append(torch.full((n_y,), cfg.rho_l, dtype=dt, device=dev))
        wphase.append(torch.zeros(n_y, dtype=torch.long, device=dev))
    # Corner wall particles: the four box corners are missing from the
    # edge-wall lattices, which truncates the support of the corner fluid
    # particles and biases their number density (measured 5.4 % deficit at
    # R/dx = 10).  Add the corner points so the support is complete.
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cx = 0.0 if sx < 0 else Lx
            cy = 0.0 if sy < 0 else Ly
            for layer in range(cfg.wall_layers):
                off = (0.5 + layer) * dx
                wpos.append(torch.tensor([[cx + sx * off, cy + sy * off]],
                                          dtype=dt, device=dev))
                wrho.append(torch.full((1,), cfg.rho_l, dtype=dt, device=dev))
                wphase.append(torch.zeros(1, dtype=torch.long, device=dev))

    return {
        "pos": pos, "mass": mass, "rho0": rho0, "phase": phase,
        "wall_pos": torch.cat(wpos, dim=0),
        "wall_rho0": torch.cat(wrho),
        "wall_phase": torch.cat(wphase),
        "volume0": volume0,
        "compression": ratio,
    }


# --------------------------------------------------------------------------- #
# Right-hand side
# --------------------------------------------------------------------------- #

def _fast_mixture_csf(
    pos: torch.Tensor, mass: torch.Tensor, phase: torch.Tensor,
    pairs: torch.Tensor, h: float, cfg: BubbleConfig,
) -> torch.Tensor:
    """Fast mixture-material CSF surface tension (manual 2x2 inverse).

    Replaces the library ``mixture_surface_tension_force`` (whose
    ``mls_divergence`` calls ``torch.linalg.inv`` on a batched (N,2,2)
    tensor and takes ~100 s for 80 k particles) with an equivalent
    assembly that reuses the library ``_mls_operators`` (fast) and
    inverts the 2x2 MLS matrix by hand (~0.01 s).
    """
    from tensorsph.csf_mixture import (
        MixtureMaterial, MixtureMaterialSet, mixture_color, particle_volume,
    )
    from tensorsph.csf_consistent import (
        _mls_operators, mls_gradient, shepard_smooth,
    )
    from tensorsph.droplet_impact import cubic_spline_gradient

    n = pos.shape[0]
    dev, dt = pos.device, pos.dtype
    materials = MixtureMaterialSet(
        materials=(MixtureMaterial("liquid", cfg.rho_l),
                   MixtureMaterial("gas", cfg.rho_g)),
        sigma={(0, 1): cfg.sigma},
    )
    vol = particle_volume(mass, phase, materials)
    sigma = cfg.sigma

    # Colour and consistent gradient.
    color, _ = mixture_color(pos, vol, phase, pairs, h, 1)
    grad_c = mls_gradient(pos, color, vol, pairs, h)
    mag = torch.linalg.vector_norm(grad_c, dim=1, keepdim=True)
    tiny = 1.0e-12
    normal = torch.where(mag > tiny, -grad_c / mag.clamp_min(tiny),
                         torch.zeros_like(grad_c))
    if pairs.numel() == 0:
        return torch.zeros_like(pos)
    normal = shepard_smooth(normal, pos, vol, pairs, h, passes=2)
    norm = torch.linalg.vector_norm(normal, dim=1, keepdim=True)
    normal = torch.where(mag > tiny, normal / norm.clamp_min(tiny), normal)

    # Curvature = div(n) via the MLS operator with a manual 2x2 inverse.
    i, j = pairs.unbind(dim=1)
    delta = pos[i] - pos[j]
    gw = cubic_spline_gradient(delta, h)
    dn = normal[j] - normal[i]
    contrib = torch.einsum("pa,pb->pab", dn, gw)
    s = torch.zeros((n, 2, 2), dtype=dt, device=dev)
    s = s.index_add(0, i, vol[j, None, None] * contrib)
    s = s.index_add(0, j, vol[i, None, None] * contrib)

    big_m, _ = _mls_operators(pos, vol, pairs, h)
    m00 = big_m[:, 0, 0]
    m01 = big_m[:, 0, 1]
    m11 = big_m[:, 1, 1]
    det = (m00 * m11 - m01 * m01).clamp_min(1.0e-30)
    inv00 = m11 / det
    inv01 = -m01 / det
    inv11 = m00 / det
    # div(n)_i = sum_{ab} S_i[a,b] (M_i^{-1})[b,a]
    kappa = (s[:, 0, 0] * inv00 + s[:, 0, 1] * inv01
             + s[:, 1, 0] * inv01 + s[:, 1, 1] * inv11)

    # Force density: f = -sigma * kappa * |grad c| * n.
    delta_s = mag[:, 0]
    force_density = (-sigma * kappa * delta_s)[:, None] * normal
    rho = materials.rho0_of(phase)
    return force_density / rho[:, None]


def bubble_rhs(
    pos: torch.Tensor, vel: torch.Tensor, mass: torch.Tensor,
    rho0: torch.Tensor, phase: torch.Tensor, cfg: BubbleConfig,
    wall_pos: torch.Tensor, wall_rho0: torch.Tensor, wall_phase: torch.Tensor,
    pairs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Acceleration and state of the two-phase bubble system.

    Returns ``(rho, pressure, acc, ratio)`` for the fluid particles.
    """
    h = cfg.h
    n = pos.shape[0]
    dev, dt = pos.device, pos.dtype

    nw = wall_pos.shape[0]
    all_pos = torch.cat((pos, wall_pos), dim=0)
    all_mass = torch.cat((mass, wall_rho0 * (cfg.dx * cfg.dx)))
    all_rho0 = torch.cat((rho0, wall_rho0))
    all_phase = torch.cat((phase, wall_phase))
    all_vel = torch.cat((vel, torch.zeros_like(wall_pos)))

    if pairs is None:
        pairs = cell_linked_pairs(all_pos, 2.0 * h)

    delta0 = lattice_kernel_sum(h, cfg.dx)
    # Number-density (volume) continuity form with hydrostatic reference.
    delta = _number_density(all_pos, pairs, h)
    # Reference: delta_ref = delta0 * s0 (s0 = hydrostatic compression).
    # For the fluid: s0 = compression (from build_bubble).
    # For the walls: s0 = 1 (no hydrostatic compression).
    s0_fluid = cfg._compression  # set by the caller
    s0 = torch.cat((s0_fluid, torch.ones(nw, dtype=dt, device=dev)))
    delta_ref = delta0 / s0.clamp_min(0.5)
    ratio = (delta / delta_ref).clamp_min(0.5)
    rho_all = all_rho0 * ratio
    bulk = all_rho0 * cfg.sound_speed ** 2 / cfg.gamma
    pressure_all = (bulk * (ratio.pow(cfg.gamma) - 1.0)).clamp_min(0.0)

    gravity = torch.zeros_like(pos)
    gravity[:, 1] = -cfg.g

    if pairs.numel() == 0:
        return rho_all[:n], pressure_all[:n], gravity, ratio[:n]

    i, j = pairs.unbind(dim=1)
    sep = all_pos[i] - all_pos[j]
    wij, grad_w = pair_kernels(sep, h)

    # Wall pressure extrapolation (Adami et al. 2012, eq. 11).
    if nw:
        i_fluid = i < n
        crossing = i_fluid != (j < n)
        fluid_idx = torch.where(i_fluid, i, j)
        wall_idx = (torch.where(i_fluid, j, i) - n).clamp(0, nw - 1)
        weight = torch.where(crossing, wij, torch.zeros_like(wij))
        dy = torch.where(i_fluid, -sep[:, 1], sep[:, 1])
        source = pressure_all[fluid_idx] + rho_all[fluid_idx] * (-cfg.g * dy)
        num = torch.zeros(nw, dtype=dt, device=dev).index_add(0, wall_idx, source * weight)
        den = torch.zeros(nw, dtype=dt, device=dev).index_add(0, wall_idx, weight)
        wall_p = (num / den.clamp_min(1.0e-30)).clamp_min(0.0)
        wall_ratio = (wall_p / (wall_rho0 * cfg.sound_speed ** 2 / cfg.gamma) + 1.0).pow(1.0 / cfg.gamma)
        pressure_all = torch.cat((pressure_all[:n], wall_p))
        rho_all = torch.cat((rho_all[:n], wall_rho0 * wall_ratio))

    # First-order-consistent (moment / MLS) pressure gradient.
    #
    # The symmetric density-contrast form is exact for a constant pressure
    # field on a complete support only; at the box walls and the bubble
    # surface the support is truncated and it radiates an O(1) spurious
    # force (measured: max|a - g| ~ 5e5 m/s^2 on the initial hydrostatic
    # state, which diverges the WCSPH run within ~20 steps).  The moment
    # form reconstructs the gradient from the moment matrix,
    #
    #   A_i = sum_j V_j grad_i W_ij (x_j - x_i)^T,
    #   S_i = sum_j V_j (p_j - p_i) grad_i W_ij,
    #   grad p_i = A_i^{-1} S_i,
    #
    # which is exact for any *linear* pressure field at every particle whose
    # moment matrix is invertible, independently of how the support is
    # truncated (tensorsph.wellbalanced, docs/verification_lake_at_rest_
    # wellbalanced.md).  The hydrostatic field p(y) = rho_l g (Ly - y) is
    # linear, so the discrete state is at rest and no acoustic transient is
    # radiated.  Particles whose support is too one-sided (condition number
    # above the cap) fall back to the uncorrected sum, as in wellbalanced.
    vol_all = all_mass / rho_all.clamp_min(1.0e-30)
    dxv = all_pos[j] - all_pos[i]
    outer = grad_w.unsqueeze(2) * dxv.unsqueeze(1)
    A = torch.zeros((n + nw, 2, 2), dtype=dt, device=dev)
    A = A.index_add(0, i, vol_all[j, None, None] * outer)
    A = A.index_add(0, j, vol_all[i, None, None] * outer)
    dp = pressure_all[j] - pressure_all[i]
    S = torch.zeros((n + nw, 2), dtype=dt, device=dev)
    S = S.index_add(0, i, (vol_all[j] * dp)[:, None] * grad_w)
    S = S.index_add(0, j, (vol_all[i] * dp)[:, None] * grad_w)
    a00, a01, a11 = A[:, 0, 0], A[:, 0, 1], A[:, 1, 1]
    det = (a00 * a11 - a01 * a01)
    scale = (a00.abs() + a11.abs()).clamp_min(1.0e-300)
    condition = (scale * scale / det.abs().clamp_min(1.0e-300))
    usable = det.abs() > 1.0e-300
    det_safe = torch.where(usable, det, torch.ones_like(det))
    inv00 = a11 / det_safe
    inv01 = -a01 / det_safe
    inv11 = a00 / det_safe
    gp0 = inv00 * S[:, 0] + inv01 * S[:, 1]
    gp1 = inv01 * S[:, 0] + inv11 * S[:, 1]
    gp0 = torch.where(usable, gp0, S[:, 0])
    gp1 = torch.where(usable, gp1, S[:, 1])
    acc_pressure = torch.stack((-gp0, -gp1), dim=1) / rho_all[:, None]
    acc_pressure = acc_pressure[:n]

    # Morris viscous Laplacian (per-phase kinematic viscosity).
    nu = torch.where(all_phase == 1,
                     torch.full_like(all_rho0, 1.5e-5),  # nu_g ~ 1.5e-5 m^2/s
                     torch.full_like(all_rho0, cfg.nu_l))
    fluid_pair = (i < n) & (j < n)
    visc_scale = (VISCOUS_LAPLACIAN_FACTOR * 0.5 * (nu[i] + nu[j]) * fluid_pair.to(dt))[:, None]
    dv = all_vel[i] - all_vel[j]
    denom = sep.square().sum(dim=1) + 0.01 * h * h
    laplace_weight = torch.relu(-(sep * grad_w).sum(dim=1)) / denom
    visc_i = (-visc_scale * dv * (all_mass[j] / rho_all[j] * laplace_weight)[:, None])
    visc_j = (visc_scale * dv * (all_mass[i] / rho_all[i] * laplace_weight)[:, None])
    acc_visc = torch.zeros((n + nw, 2), dtype=dt, device=dev)
    acc_visc = acc_visc.index_add(0, i, visc_i)
    acc_visc = acc_visc.index_add(0, j, visc_j)

    # Surface tension (fast mixture CSF with manual 2x2 inverse).
    if cfg.use_st:
        acc_st = _fast_mixture_csf(all_pos, all_mass, all_phase, pairs, h, cfg)[:n]
    else:
        acc_st = torch.zeros_like(acc_pressure)

    return (rho_all[:n], pressure_all[:n],
            acc_pressure + acc_visc[:n] + acc_st + gravity, ratio[:n])


def _number_density(pos: torch.Tensor, pairs: torch.Tensor, h: float) -> torch.Tensor:
    """``delta_i = sum_j W_ij`` (self contribution included)."""
    n = pos.shape[0]
    dt = pos.dtype
    dev = pos.device
    own = cubic_spline_kernel(torch.zeros((), dtype=dt, device=dev), h)
    out = torch.full((n,), float(own), dtype=dt, device=dev)
    if pairs.numel() == 0:
        return out
    i, j = pairs.unbind(dim=1)
    w = cubic_spline_kernel(torch.linalg.vector_norm(pos[i] - pos[j], dim=1), h)
    out = out.index_add(0, i, w)
    out = out.index_add(0, j, w)
    return out


def stable_dt(cfg: BubbleConfig, max_speed: float) -> float:
    """Acoustic Courant + gravity + viscous limits, capped by ``dt_cap``."""
    h = cfg.h
    dt_c = cfg.max_courant * h / (cfg.sound_speed + max_speed)
    dt_g = 0.25 * math.sqrt(h / cfg.g)
    dt_v = 0.125 * h * h / max(cfg.nu_l, 1e-30)
    return cfg.safety_dt * min(cfg.dt_cap, dt_c, dt_g, dt_v)


# --------------------------------------------------------------------------- #
# Time integration
# --------------------------------------------------------------------------- #

def run(cfg: BubbleConfig, progress=None) -> dict:
    """Integrate the bubble rise and measure the terminal velocity."""
    torch.manual_seed(0)
    state = build_bubble(cfg)
    pos = state["pos"].clone()
    vel = torch.zeros_like(pos)
    mass, rho0, phase = state["mass"], state["rho0"], state["phase"]
    wall_pos, wall_rho0, wall_phase = state["wall_pos"], state["wall_rho0"], state["wall_phase"]
    cfg._compression = state["compression"]

    n = pos.shape[0]
    n_gas = int(phase.sum())
    print(f"particles: {n} (gas: {n_gas}), dx = {cfg.dx:.2e} m, h = {cfg.h:.2e} m")

    pairs = cell_linked_pairs(torch.cat((pos, wall_pos)), 2.0 * cfg.h)
    t, dt, steps, pair_age = 0.0, cfg.dt_cap, 0, 0

    # Time series of the gas-phase centroid velocity.
    times, uy_gas, uy_liquid = [], [], []
    t0 = time.time()

    def sample(t_val):
        gas_mask = phase == 1
        if gas_mask.any():
            uy_gas.append(float(vel[gas_mask, 1].mean()))
        liq_mask = phase == 0
        if liq_mask.any():
            uy_liquid.append(float(vel[liq_mask, 1].mean()))
        times.append(t_val)

    sample(0.0)
    diverged = False
    mach_limit = 0.3  # WCSPH validity: Mach < 0.3
    while t < cfg.t_end:
        rho, pressure, acc, ratio = bubble_rhs(
            pos, vel, mass, rho0, phase, cfg, wall_pos, wall_rho0, wall_phase, pairs,
        )
        vel = vel + dt * acc
        pos = pos + dt * vel
        t += dt
        steps += 1
        pair_age += 1
        speed = float(vel.norm(dim=1).max())
        if pair_age >= cfg.pair_rebuild_every:
            pairs = cell_linked_pairs(torch.cat((pos, wall_pos)), 2.0 * cfg.h)
            pair_age = 0
        if steps % cfg.output_every == 0:
            sample(t)
            if progress is not None and steps % (cfg.output_every * 10) == 0:
                elapsed = time.time() - t0
                progress(t, speed, steps, elapsed)
        # Divergence guard: leave the WCSPH validity range or go non-finite.
        if (not math.isfinite(speed)) or speed > mach_limit * cfg.sound_speed:
            diverged = True
            sample(t)
            break
        dt = stable_dt(cfg, speed)

    # Terminal velocity: mean of the last 20 % of the time series (only
    # meaningful if the run did not diverge and reached a plateau).
    n_tail = max(1, len(times) // 5)
    tail_uy = uy_gas[-n_tail:]
    u_terminal = float(sum(tail_uy) / len(tail_uy)) if tail_uy else float("nan")

    return {
        "diverged": diverged,
        "mach_at_end": (float(vel.norm(dim=1).max()) / cfg.sound_speed
                        if not diverged else float("inf")),
        "config": {
            "R": cfg.R, "g": cfg.g, "mu_l": cfg.mu_l, "rho_g": cfg.rho_g,
            "rho_l": cfg.rho_l, "sigma": cfg.sigma, "bubble_y0": cfg.bubble_y0,
            "Lx": cfg.Lx, "Ly": cfg.Ly, "R_over_dx": cfg.R_over_dx,
            "dx": cfg.dx, "h": cfg.h, "sound_speed": cfg.sound_speed,
            "t_end": cfg.t_end, "gamma": cfg.gamma,
        },
        "derived": {
            "particles": n, "gas_particles": n_gas, "steps": steps,
            "final_dt": dt, "end_time": t,
            "wall_particles": int(wall_pos.shape[0]),
        },
        "u_terminal": u_terminal,
        "series": {"t": times, "uy_gas": uy_gas, "uy_liquid": uy_liquid},
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="SPH-BUBBLE-RISE benchmark")
    ap.add_argument("--R-over-dx", type=float, default=10.0)
    ap.add_argument("--t-end", type=float, default=0.01)
    ap.add_argument("--sound-speed", type=float, default=30.0)
    ap.add_argument("--out", type=str, default="benchmarks/SPH-BUBBLE-RISE/out")
    ap.add_argument("--ref", type=float, default=0.128)
    ap.add_argument("--rel-tol", type=float, default=0.15)
    ap.add_argument("--Lx", type=float, default=0.02,
                    help="domain width (spec 0.1 is infeasible on CPU at R/dx=10)")
    ap.add_argument("--Ly", type=float, default=0.04,
                    help="domain height (spec 0.5 is infeasible on CPU at R/dx=10)")
    ap.add_argument("--bubble-y0", type=float, default=0.01,
                    help="initial bubble centre height")
    args = ap.parse_args()

    cfg = BubbleConfig(
        R_over_dx=args.R_over_dx,
        t_end=args.t_end,
        sound_speed=args.sound_speed,
        Lx=args.Lx,
        Ly=args.Ly,
        bubble_y0=args.bubble_y0,
    )

    def progress(t, speed, steps, elapsed):
        print(f"  t = {t:.4e} s  steps = {steps}  max_speed = {speed:.3e} m/s  elapsed = {elapsed:.1f} s")

    result = run(cfg, progress=progress)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.json", "w") as f:
        json.dump(result, f, indent=2)

    # Verdict.
    ref = args.ref
    got = result["u_terminal"]
    if result.get("diverged"):
        verdict = "FAIL"
        rel_error = None
        got_out = None
        notes = (f"R/dx = {args.R_over_dx}, t_end = {args.t_end} s, "
                 f"sound_speed = {args.sound_speed} m/s. DIVERGED: max_speed "
                 f"exceeded 0.3*c0 (WCSPH validity) or went non-finite before "
                 f"any terminal velocity could be measured; U_terminal is null.")
    else:
        rel_error = abs(got - ref) / abs(ref) if ref != 0 else float("inf")
        verdict = "PASS" if rel_error <= args.rel_tol else "FAIL"
        got_out = got
        notes = (f"R/dx = {args.R_over_dx}, t_end = {args.t_end} s, "
                 f"sound_speed = {args.sound_speed} m/s. "
                 f"U_terminal = {got:.4f} m/s vs ref = {ref:.4f} m/s "
                 f"(rel_error = {rel_error:.1%}).")
    verdict_dict = {
        "mission_id": 33119,
        "round": 1,
        "verdict": verdict,
        "ref": {"terminal_rise_velocity_U_terminal": ref},
        "got": {"terminal_rise_velocity_U_terminal": got_out},
        "rel_error": {"terminal_rise_velocity_U_terminal": rel_error},
        "tolerance": {"rel_tol": args.rel_tol,
                      "quantity": "terminal_rise_velocity_U_terminal"},
        "repro_cmd": (f"PYTHONPATH=src:. python benchmarks/SPH-BUBBLE-RISE/run.py "
                      f"--R-over-dx {args.R_over_dx} --t-end {args.t_end} "
                      f"--sound-speed {args.sound_speed} "
                      f"--Lx {args.Lx} --Ly {args.Ly} --bubble-y0 {args.bubble_y0} "
                      f"--out {args.out}"),
        "artifacts": ["benchmarks/SPH-BUBBLE-RISE/out/results.json"],
        "notes": notes,
    }
    with open(out / "verdict.json", "w") as f:
        json.dump(verdict_dict, f, indent=2)

    if got_out is None:
        print(f"\nverdict: {verdict}  (diverged, U_terminal not measurable)")
    else:
        print(f"\nverdict: {verdict}  U_terminal = {got_out:.4f} m/s  "
              f"ref = {ref:.4f} m/s  rel_error = {rel_error:.1%}")


if __name__ == "__main__":
    main()
