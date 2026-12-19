"""2-D NACA0012 airfoil at Re=1000, AoA=10 deg.

This case simulates an incompressible 2-D flow past a fixed NACA0012 airfoil
(chord c=1 m) at Re=U c/nu=1000 and angle of attack 10 deg.
The steady lift and drag coefficients are the two canonical correctness targets.

Reference: Shams, J., et al. (2013) 'A numerical study of the flow past a
NACA0012 airfoil at low Reynolds numbers', Int. J. Heat Fluid Flow 41:1-12.
Cl = 0.078, Cd = 0.021 at Re=1000, AoA=10 deg.

Implementation notes (R1 rewrite, mission m33216)
--------------------------------------------------
The first implementation of this case had five defects that made the reported
lift/drag numbers physically meaningless; all are fixed here:

1. *Thickness.* The profile used ``t = 0.20`` (a NACA0020) instead of the
   NACA0012 thickness ``t = 0.12``.  :func:`naca0012_half_thickness` now
   implements the 4-digit distribution with ``t = 12%`` and a closed trailing
   edge (``a4 = -0.1036``), which is what "NACA0012" means.
2. *Body shape.* The fluid lattice was carved by the airfoil's *bounding box*
   (a 1.0 c x 0.4 c rectangle), not by the airfoil, so the solved body was a
   rectangle 3.3x thicker than the profile.  The fluid is now removed where the
   rotated airfoil profile says it is solid, and the solid body is filled with
   wall particles sitting on exactly the removed lattice sites (the
   density-complete wall construction used by the verified
   SPH-KARMAN-VORTEX-STREET and SPH-SQUARE-CYLINDER-RE100 benchmarks).
3. *Boundaries.* The domain was a closed box with a solid, no-slip *inlet*
   wall at ``x = 0`` perpendicular to the free stream.  The channel is now
   periodic in x (minimum-image pair list) with three wall layers above and
   below, and the free stream is along +x with the airfoil rotated about its
   quarter chord by the angle of attack.
4. *Lattice mass.* The fluid used the plain ``rho0 dx^2`` lattice mass, so the
   interior started at ``rho/rho0 = 1 + b`` with ``b = 5.88e-3`` and the Tait
   law turned that into a uniform ~590 Pa background pressure, the same order
   as the dynamic pressure ``0.5 rho0 U^2 = 500 Pa``.  The lattice-calibrated
   mass (``density_calibration = True``) is used for fluid and wall alike.
5. *Time step and measurement window.* ``dt`` was clamped to 2e-4 s, ten times
   below the acoustic Courant limit, and ``t_end = 50 s`` was shorter than
   ``settle + measure = 60 s``, so the averaging window was never integrated
   (the old "Cl = 0.075" was a single instantaneous force sample).  ``dt`` is
   now set from the acoustic/viscous Courant limits and
   ``t_end = (settle + measure) * c / U``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from .droplet_impact import (
    Config,
    calibrated_particle_mass,
    cell_centres,
    resolve_device,
    rhs,
)


@dataclass
class Naca0012Config(Config):
    """Geometry, boundary and time-stepping parameters for the NACA0012 case."""

    # Flow parameters
    U: float = 1.0          # Free-stream velocity [m/s]
    c: float = 1.0          # Chord length [m]
    Re: float = 1000.0      # Reynolds number
    nu: float = 0.001       # Kinematic viscosity [m^2/s]
    rho0: float = 1000.0    # Density [kg/m^3]
    AoA_deg: float = 10.0   # Angle of attack [deg]

    # Domain parameters
    domain_Lx_over_c: float = 40.0
    domain_Ly_over_c: float = 12.0
    airfoil_x_over_c: float = 5.0

    # Resolution
    dx: float = 0.05        # Particle spacing [m] (c/dx = 20 by default)

    # Solver parameters
    sound_speed: float = 20.0  # m/s (Mach ~ 0.1)
    wall_friction: float = 1.0  # No-slip wall
    # Number of chord transit times (c/U) the wake is allowed to develop and
    # the number of chord transit times the force is averaged over.
    settle_flowthrough: float = 50.0
    measure_periods: float = 10.0

    # Constant-mass-flow driver for the periodic channel.  With static no-slip
    # floor/ceiling walls the periodic channel has no momentum source, so the
    # mean streamwise velocity decays (measured: -1.6e-3 m/s^2 at c/dx=20,
    # i.e. ~10% over the 60 s window).  When ``target_mean_u > 0`` a uniform
    # body acceleration ``(target_mean_u - U_mean) / flow_relax_time`` is added
    # every step, which turns the periodic channel into a constant-flow-rate
    # channel (the standard periodic-airfoil arrangement).  ``0`` disables it.
    target_mean_u: float = 0.0
    flow_relax_time: float = 1.0

    # Geometry / wall construction
    thickness: float = 0.12    # NACA0012 relative thickness t/c
    wall_layers: int = 3       # channel floor/ceiling wall layers
    wall_clearance: float = 0.3  # drop fluid particles closer than this * dx

    # Derived quantities, filled in __post_init__
    domain_Lx: float = 0.0
    domain_Ly: float = 0.0
    airfoil_x: float = 0.0
    AoA_rad: float = 0.0
    t_settle: float = 0.0
    t_measure: float = 0.0
    t_end: float = 0.0

    def __post_init__(self):
        self.domain_Lx = self.domain_Lx_over_c * self.c
        self.domain_Ly = self.domain_Ly_over_c * self.c
        self.airfoil_x = self.airfoil_x_over_c * self.c
        self.AoA_rad = math.radians(self.AoA_deg)
        # Horizontal channel: no gravity.
        self.gravity = 0.0
        # Viscosity from Re.
        self.viscosity = self.nu
        # Calibrated lattice mass: without it the Tait law turns the discrete
        # lattice bias b into a spurious background pressure ~ rho0 c0^2 b.
        self.density_calibration = True
        # Time step from the acoustic Courant limit and the viscous limit.
        h = self.h_factor * self.dx
        acoustic = self.max_courant * h / self.sound_speed
        viscous = 0.125 * h * h / max(self.viscosity, 1.0e-30)
        self.dt = min(acoustic, viscous)
        # Measurement window: settle and measure are chord transit times c/U.
        self.t_settle = self.settle_flowthrough * self.c / self.U
        self.t_measure = self.measure_periods * self.c / self.U
        self.t_end = self.t_settle + self.t_measure

    @property
    def q_ref(self) -> float:
        """Dynamic pressure times the unit-span chord: force -> C_l/C_d."""
        return 0.5 * self.rho0 * self.U ** 2 * self.c


@dataclass
class Naca0012Run:
    times: List[float] = field(default_factory=list)
    lift_coeff: List[float] = field(default_factory=list)
    drag_coeff: List[float] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    steps_taken: int = 0
    simulated_time: float = 0.0
    mass_error: float = 0.0
    max_speed: float = 0.0
    escaped: int = 0


# --------------------------------------------------------------------------- #
# Airfoil geometry
# --------------------------------------------------------------------------- #

def naca0012_half_thickness(x_norm, thickness: float = 0.12,
                            closed: bool = True):
    """Half thickness ``y_t/c`` of the NACA 4-digit profile at ``x/c``.

    ``x_norm`` may be a float or a tensor; values outside ``[0, 1]`` clamp to
    the (zero-thickness) ends.  ``closed=True`` uses the closed trailing edge
    coefficient ``a4 = -0.1036`` so that ``y_t(1) == 0`` exactly.
    """
    a4 = -0.1036 if closed else -0.1015
    xn = x_norm.clamp(0.0, 1.0) if torch.is_tensor(x_norm) else min(max(float(x_norm), 0.0), 1.0)
    root = xn.sqrt() if torch.is_tensor(xn) else math.sqrt(xn)
    return 5.0 * thickness * (0.2969 * root
                              - 0.1260 * xn
                              - 0.3516 * xn ** 2
                              + 0.2843 * xn ** 3
                              + a4 * xn ** 4)


def rotated_airfoil_frame(x, y, cfg: Naca0012Config):
    """Chord-frame coordinates ``(X/c, Y)`` of world points ``(x, y)``.

    The airfoil chord runs from the leading edge at ``x = cfg.airfoil_x`` along
    +x when ``AoA = 0``; a positive angle of attack rotates the body nose-up
    (clockwise in the plane) about the quarter-chord point, so the free stream
    stays along +x.
    """
    ca = math.cos(cfg.AoA_rad)
    sa = math.sin(cfg.AoA_rad)
    x0 = cfg.airfoil_x + 0.25 * cfg.c
    y0 = 0.5 * cfg.domain_Ly
    dxr = x - x0
    dyr = y - y0
    # body = R(+AoA) (world - origin): the inverse of the clockwise body rotation
    X = (dxr * ca - dyr * sa) / cfg.c + 0.25
    Y = dxr * sa + dyr * ca
    return X, Y


def airfoil_inside(x: torch.Tensor, y: torch.Tensor,
                   cfg: Naca0012Config) -> torch.Tensor:
    """Boolean mask of world points that fall inside the rotated NACA0012."""
    X, Y = rotated_airfoil_frame(x, y, cfg)
    yt = naca0012_half_thickness(X, cfg.thickness) * cfg.c
    return (X >= 0.0) & (X <= 1.0) & (Y.abs() <= yt)


def naca0012_particles(cfg: Naca0012Config, device: torch.device):
    """Fluid lattice, wall particles and the airfoil wall count.

    Returns ``(fluid, wall, airfoil_count)`` where the first ``airfoil_count``
    rows of ``wall`` are the airfoil body particles.

    Construction
    ------------
    * The fluid + body lattice is the regular ``dx`` lattice of
      ``[0, Lx] x [0, Ly]`` (cell centres, x periodic).
    * Lattice sites inside the rotated NACA0012 belong to the body: they are
      removed from the fluid and become wall particles at exactly their lattice
      position, so the fluid just outside the surface keeps a complete kernel
      support and starts at ``rho0``.
    * The channel floor and ceiling are ``wall_layers`` rows of wall particles
      anchored half a spacing outside ``y = 0`` and ``y = Ly`` (the same
      construction as the verified channel benchmarks).
    """
    xs = cell_centres(cfg.domain_Lx, cfg.dx, device)
    ys = cell_centres(cfg.domain_Ly, cfg.dx, device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    lattice = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)

    inside = airfoil_inside(lattice[:, 0], lattice[:, 1], cfg)
    fluid = lattice[~inside]
    airfoil_wall = lattice[inside]

    # Channel floor / ceiling wall bands, anchored half a spacing outside the
    # lattice rows so the first fluid row sits ~ dx from the wall column.
    rows = []
    for layer in range(1, cfg.wall_layers + 1):
        off = (layer - 0.5) * cfg.dx
        rows.append(torch.stack((xs, torch.full_like(xs, -off)), dim=-1))
        rows.append(torch.stack((xs, torch.full_like(xs, cfg.domain_Ly + off)), dim=-1))
    channel_wall = torch.cat(rows, dim=0)

    # Drop fluid particles that sit closer than wall_clearance * dx to a wall
    # particle (the airfoil wall lies on the fluid lattice, so this only trims
    # the handful of sites that land on the stair-step boundary corner).
    if cfg.wall_clearance > 0.0 and airfoil_wall.shape[0] > 0:
        min2 = (cfg.wall_clearance * cfg.dx) ** 2
        keep = torch.ones(fluid.shape[0], dtype=torch.bool, device=device)
        for s in range(0, airfoil_wall.shape[0], 1024):
            w = airfoil_wall[s:s + 1024]
            d2 = ((fluid[:, None, :] - w[None, :, :]) ** 2).sum(dim=-1)
            keep &= ~(d2 < min2).any(dim=1)
        fluid = fluid[keep]

    if airfoil_wall.shape[0] == 0:
        raise ValueError(
            "the fluid lattice carves no particle inside the airfoil: dx="
            f"{cfg.dx:g} is too coarse for a {cfg.thickness:.0%} thick profile "
            f"(chord/dx = {cfg.c / cfg.dx:g})")

    wall = torch.cat((airfoil_wall, channel_wall), dim=0)
    return fluid, wall, int(airfoil_wall.shape[0])


def naca0012_geometry(cfg: Naca0012Config, device: torch.device) -> Tuple[torch.Tensor, int]:
    """Wall particles (airfoil body first) and the airfoil particle count."""
    _, wall, airfoil_count = naca0012_particles(cfg, device)
    return wall, airfoil_count


# --------------------------------------------------------------------------- #
# Periodic-x neighbour list (minimum image)
# --------------------------------------------------------------------------- #

def build_periodic_pairs(fluid_pos: torch.Tensor, wall_pos: torch.Tensor,
                         h: float, Lx: float,
                         cutoff: Optional[float] = None) -> torch.Tensor:
    """Unordered neighbour pairs of an x-periodic particle set.

    Cell-linked list with the x cell index wrapped, so the seam at
    ``x = 0 / Lx`` is handled like every other cell: every interaction inside
    the minimum-image support appears exactly once, and wall-wall pairs are
    dropped.  ``cutoff`` defaults to ``2 h``; pass ``2 h + skin`` when the list
    is reused over several steps (:class:`PeriodicPairCache`).
    """
    if cutoff is None:
        cutoff = 2.0 * h
    all_pos = torch.cat((fluid_pos, wall_pos), dim=0)
    n = fluid_pos.shape[0]
    N = all_pos.shape[0]
    # The x cells must tile the period exactly, otherwise a minimum-image pair
    # across the seam can sit two wrapped cell indices apart.
    nx = max(1, int(math.floor(Lx / cutoff)))
    cell = Lx / nx
    y0 = float(all_pos[:, 1].min())
    y1 = float(all_pos[:, 1].max())
    ny = max(1, int(math.ceil((y1 - y0) / cell)) + 1)
    cx = torch.floor(all_pos[:, 0] / cell).long() % nx
    cy = torch.floor((all_pos[:, 1] - y0) / cell).long()
    key = cx * ny + cy
    order = torch.argsort(key, stable=True)
    skey = key[order]
    idx = torch.arange(N, device=all_pos.device)
    rows = []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            tkey = ((cx + ox) % nx) * ny + (cy + oy)
            valid_cell = (cy + oy >= 0) & (cy + oy < ny)
            tkey = tkey.clamp(0, nx * ny - 1)
            lo = torch.searchsorted(skey, tkey).clamp(max=N - 1)
            hi = torch.searchsorted(skey, tkey, side="right")
            cnt = torch.where(valid_cell, hi - lo, torch.zeros_like(hi))
            maxcnt = int(cnt.max())
            if maxcnt == 0:
                continue
            offs = torch.arange(maxcnt, device=all_pos.device)
            cand_idx = (lo[:, None] + offs[None, :]).clamp(max=N - 1)
            cand = order[cand_idx]
            ok = offs[None, :] < cnt[:, None]
            d = all_pos[cand] - all_pos[idx[:, None], :]
            d[..., 0] -= Lx * torch.round(d[..., 0] / Lx)
            ok &= (d * d).sum(-1) < cutoff * cutoff
            i_idx = idx[:, None].expand_as(cand)
            ok &= cand > i_idx
            ok &= (i_idx < n) | (cand < n)  # no wall-wall pairs
            rr, cc = torch.nonzero(ok, as_tuple=True)
            rows.append(torch.stack((idx[rr], cand[rr, cc]), dim=1))
    if not rows:
        return torch.zeros((0, 2), dtype=torch.long, device=all_pos.device)
    return torch.cat(rows, dim=0)


class PeriodicPairCache:
    """x-periodic pair list with Verlet-skin reuse for the moving fluid."""

    def __init__(self, h: float, Lx: float, skin_factor: float = 0.25):
        self.h = h
        self.Lx = Lx
        self.skin = skin_factor * h
        self.pairs = None
        self.snap = None

    def get(self, fluid_pos: torch.Tensor, wall_pos: torch.Tensor):
        if self.pairs is None:
            self.pairs = build_periodic_pairs(
                fluid_pos, wall_pos, self.h, self.Lx,
                cutoff=2.0 * self.h + self.skin)
            self.snap = fluid_pos.clone()
            return self.pairs
        moved = float((fluid_pos - self.snap).abs().max())
        if moved > 0.5 * self.skin:
            self.pairs = build_periodic_pairs(
                fluid_pos, wall_pos, self.h, self.Lx,
                cutoff=2.0 * self.h + self.skin)
            self.snap = fluid_pos.clone()
        return self.pairs


# --------------------------------------------------------------------------- #
# Case driver
# --------------------------------------------------------------------------- #

def run_case(cfg: Naca0012Config, max_steps: Optional[int] = None,
             state: Optional[dict] = None,
             ckpt_path: Optional[str] = None,
             ckpt_every: int = 2000) -> Naca0012Run:
    """Integrate the case and time-average the airfoil force.

    ``state`` is an optional checkpoint dict (``step``, ``positions``,
    ``velocity``, ``samples``) that continues a split run; the updated
    checkpoint is returned in ``run.checkpoint`` so a long integration can be
    cut into cluster chunks while keeping the force samples.
    """
    device = resolve_device(cfg.device)
    fluid, wall, airfoil_count = naca0012_particles(cfg, device)
    fluid_count = fluid.shape[0]

    if state is None:
        positions = fluid.clone()
        velocity = torch.zeros_like(positions)
        velocity[:, 0] = cfg.U        # free stream along +x; airfoil rotated
        step0 = 0
        samples: List[Tuple[float, float, float]] = []
    else:
        positions = state["positions"].to(device).clone()
        velocity = state["velocity"].to(device).clone()
        step0 = int(state["step"])
        samples = [(float(t), float(a), float(b))
                   for t, a, b in state.get("samples", [])]

    mass = torch.full((fluid_count,), calibrated_particle_mass(cfg), device=device)
    initial_mass = float(mass.sum())

    h = cfg.h_factor * cfg.dx
    cache = PeriodicPairCache(h, cfg.domain_Lx, cfg.pair_skin_factor)

    run = Naca0012Run()
    dt = cfg.dt
    q_ref = cfg.q_ref
    step = step0
    escaped = 0
    max_speed = 0.0
    rho_min = float("inf")
    rho_max = 0.0
    n_total_steps = int(round(cfg.t_end / dt))
    if max_steps is not None:
        n_total_steps = min(n_total_steps, step0 + int(max_steps))

    while step < n_total_steps:
        pairs = cache.get(positions, wall)
        rho, pressure, acc, loads = rhs(
            positions, velocity, mass, cfg, pairs=pairs, wall=wall, dt=dt,
            split=True, wrap_width=cfg.domain_Lx)

        if cfg.target_mean_u > 0.0:
            u_mean = float(velocity[:, 0].mean())
            drive = (cfg.target_mean_u - u_mean) / max(cfg.flow_relax_time, dt)
            acc[:, 0] = acc[:, 0] + drive
        velocity = velocity + dt * acc
        positions = positions + dt * velocity
        positions[:, 0] = positions[:, 0] % cfg.domain_Lx
        # Safety net only: the channel wall particles hold the fluid. Count
        # particles that leave the box instead of trusting it blindly.
        out = (positions[:, 1] < 0.0) | (positions[:, 1] > cfg.domain_Ly)
        escaped += int(out.sum())
        positions[:, 1] = positions[:, 1].clamp(0.0, cfg.domain_Ly)
        velocity[:, 1] = torch.where(out, torch.zeros_like(velocity[:, 1]),
                                     velocity[:, 1])
        step += 1
        elapsed = step * dt

        if step == 1 or step % 50 == 0:
            m = float(velocity.norm(dim=-1).max())
            max_speed = max(max_speed, m)
            rho_min = min(rho_min, float(rho.min()))
            rho_max = max(rho_max, float(rho.max()))

        if elapsed >= cfg.t_settle:
            f_airfoil = loads["reaction"][:airfoil_count].sum(dim=0)
            samples.append((elapsed, float(f_airfoil[0]) / q_ref,
                            float(f_airfoil[1]) / q_ref))

        # Periodic checkpoint so a cluster chunk that hits its wall-clock limit
        # keeps its progress; the next chunk resumes from the last one.
        if ckpt_path is not None and ckpt_every > 0 and step % ckpt_every == 0:
            _save_checkpoint(ckpt_path, step, positions, velocity, samples)

    run.steps_taken = step
    run.simulated_time = step * dt
    run.times = [s[0] for s in samples]
    run.drag_coeff = [s[1] for s in samples]
    run.lift_coeff = [s[2] for s in samples]
    run.mass_error = abs(float(mass.sum()) - initial_mass) / initial_mass
    run.max_speed = max_speed
    run.escaped = escaped

    metrics = run.metrics
    metrics["n_samples"] = len(samples)
    metrics["n_fluid"] = fluid_count
    metrics["n_wall"] = int(wall.shape[0])
    metrics["n_airfoil_wall"] = int(airfoil_count)
    metrics["dt"] = dt
    metrics["t_settle"] = cfg.t_settle
    metrics["t_end"] = cfg.t_end
    metrics["elapsed"] = run.simulated_time
    metrics["rho_min_over_rho0"] = rho_min / cfg.rho0
    metrics["rho_max_over_rho0"] = rho_max / cfg.rho0
    metrics["max_mach"] = max_speed / cfg.sound_speed
    metrics["mean_u"] = float(velocity[:, 0].mean())
    if samples:
        n = len(samples)
        cd = torch.tensor([s[1] for s in samples], dtype=torch.float64)
        cl = torch.tensor([s[2] for s in samples], dtype=torch.float64)
        metrics["Cl_avg"] = float(cl.mean())
        metrics["Cd_avg"] = float(cd.mean())
        metrics["Cl_std"] = float(cl.std(unbiased=False))
        metrics["Cd_std"] = float(cd.std(unbiased=False))
        half = n // 2
        if half > 0:
            metrics["Cl_first_half"] = float(cl[:half].mean())
            metrics["Cl_second_half"] = float(cl[half:].mean())
            metrics["Cd_first_half"] = float(cd[:half].mean())
            metrics["Cd_second_half"] = float(cd[half:].mean())
            metrics["window_stationarity_rel"] = float(
                abs(cl[half:].mean() - cl[:half].mean()) / max(abs(cl.mean()), 1e-12))
    else:
        metrics["Cl_avg"] = float("nan")
        metrics["Cd_avg"] = float("nan")
        metrics["Cl_std"] = float("nan")
        metrics["Cd_std"] = float("nan")
        metrics["window_stationarity_rel"] = float("nan")

    run.checkpoint = {
        "step": step,
        "positions": positions.detach().cpu(),
        "velocity": velocity.detach().cpu(),
        "samples": samples,
    }
    if ckpt_path is not None:
        _save_checkpoint(ckpt_path, step, positions, velocity, samples)
    return run


def _save_checkpoint(path, step, positions, velocity, samples):
    """Write the integration state + force samples to ``path`` (atomically)."""
    payload = {
        "step": int(step),
        "positions": positions.detach().cpu(),
        "velocity": velocity.detach().cpu(),
        "samples": [(float(t), float(a), float(b)) for t, a, b in samples],
    }
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    Path(tmp).replace(path)


__all__ = [
    "Naca0012Config", "Naca0012Run", "airfoil_inside", "naca0012_geometry",
    "naca0012_half_thickness", "naca0012_particles", "rotated_airfoil_frame",
    "build_periodic_pairs", "PeriodicPairCache", "run_case",
]
