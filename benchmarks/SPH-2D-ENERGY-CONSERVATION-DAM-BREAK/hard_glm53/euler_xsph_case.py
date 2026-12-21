"""Symplectic-Euler run_case with an optional XSPH velocity-smoothing pass.

Mirrors ``tensorsph.dam_break.run_case`` step for step (same integrator, same
sampling, same apply_boundary placement) and adds one XSPH pass
(``tensorsph.wave_flume.xsph_correction``, fluid-fluid pairs) after the
velocity update when ``cfg.xsph_epsilon > 0``. With ``xsph_epsilon = 0`` the
loop is bit-identical to the production ``run_case``.
"""
from __future__ import annotations

import torch

import tensorsph.dam_break as _db
from tensorsph.dam_break import front_position, make_column
from tensorsph.droplet_impact import (
    apply_boundary, next_dt, resolve_device, wall_lattice,
)
from tensorsph.neighbor_search import PairListCache
from tensorsph.wave_flume import xsph_correction


def run_case_xsph(cfg, pair_skin_factor: float | None = None,
                  snapshot_times=None):
    from tensorsph.dam_break import DamBreakRun, validate_case

    validate_case(cfg)
    device = resolve_device(cfg.device)
    top = cfg.tank_top()
    positions, mass = make_column(cfg, device)
    wall = wall_lattice(cfg, device, top=top)
    velocity = torch.zeros_like(positions)
    initial_mass = float(mass.sum())

    h = cfg.h_factor * cfg.dx
    fluid_count = positions.shape[0]
    skin = cfg.pair_skin_factor if pair_skin_factor is None else pair_skin_factor
    cache = (PairListCache(2.0 * h, skin * h, fluid_count=fluid_count)
             if skin > 0 else None)
    all_positions = torch.cat((positions, wall), dim=0)

    snap_targets = sorted(float(t) for t in (snapshot_times or []))
    snapshots: list = []
    snap_next = 0
    times: list[float] = []
    front: list[float] = []
    kinetic: list[float] = []
    potential: list[float] = []
    escaped = 0
    max_speed = 0.0
    compression_peak = torch.zeros((), dtype=torch.float64, device=device)
    speed_peak = torch.zeros((), dtype=positions.dtype, device=device)
    courant_peak = torch.zeros((), dtype=torch.float64, device=device)
    impact_limit = cfg.pool_width - 3.0 * cfg.dx
    compression_at_impact = None
    wall_impact_time = None

    dt = cfg.dt
    elapsed = 0.0
    dt_min = dt_max = dt
    target_time = cfg.steps * cfg.dt
    time_tolerance = 1.0e-12 * max(1.0, target_time)
    max_steps = cfg.steps if not cfg.adaptive_dt else 4 * cfg.steps + 1000
    xsph = getattr(cfg, "xsph_epsilon", 0.0)

    for step in range(max_steps + 1):
        if cache is None:
            pairs = None
        else:
            if wall is not None:
                all_positions[:fluid_count] = positions
            pairs, _ = cache.get(all_positions)
        step_dt = dt if not cfg.adaptive_dt else min(dt, target_time - elapsed)
        density, _, acc = _db.rhs(positions, velocity, mass, cfg, pairs=pairs,
                                  wall=wall, dt=step_dt)
        if not torch.isfinite(acc).all():
            raise FloatingPointError(f"non-finite acceleration at step {step}")
        compression_peak = torch.maximum(
            compression_peak, density.max().double() / cfg.rho0 - 1.0)
        speed_now = (torch.linalg.vector_norm(velocity, dim=-1)
                     if velocity.numel() else
                     torch.zeros(0, dtype=positions.dtype, device=device))
        if speed_now.numel():
            speed_peak = torch.maximum(speed_peak, speed_now.max())
        speed_scalar = float(speed_now.max()) if speed_now.numel() else 0.0
        courant_peak = torch.maximum(
            courant_peak,
            torch.tensor(step_dt * (cfg.sound_speed + speed_scalar)
                         / (cfg.h_factor * cfg.dx), dtype=torch.float64,
                         device=device))
        if wall_impact_time is None and float(positions[:, 0].max()) >= impact_limit:
            wall_impact_time = elapsed
            compression_at_impact = float(compression_peak)

        final = (step == cfg.steps if not cfg.adaptive_dt
                 else elapsed >= target_time - time_tolerance)
        if step % cfg.output_every == 0 or final:
            max_speed = max(max_speed, speed_scalar)
            while (snap_next < len(snap_targets)
                   and elapsed >= snap_targets[snap_next] - 1.0e-12):
                snapshots.append((elapsed, positions.detach().clone(),
                                  velocity.detach().clone()))
                snap_next += 1
            times.append(elapsed)
            front.append(front_position(positions, cfg))
            kinetic.append(float(0.5 * (mass[:, None] * velocity.square()).sum()))
            potential.append(float((mass * cfg.gravity * positions[:, 1]).sum()))
        if final:
            break
        velocity = velocity + step_dt * acc
        positions = positions + step_dt * velocity
        escaped += apply_boundary(positions, velocity, cfg, top=top)
        if xsph > 0.0 and pairs is not None and pairs.numel():
            velocity = xsph_correction(positions, velocity, mass, density,
                                       pairs, h, xsph)
        elapsed += step_dt
        if cfg.adaptive_dt:
            dt = next_dt(cfg, dt, speed_scalar)
            dt_min = min(dt_min, dt)
            dt_max = max(dt_max, dt)

    return DamBreakRun(
        times=times, front=front, kinetic_energy=kinetic,
        potential_energy=potential, mass=initial_mass, escaped=escaped,
        rebuilds=0 if cache is None else cache.rebuilds,
        max_speed=max(max_speed, float(speed_peak)),
        max_density_compression=float(compression_peak),
        compression_before_wall_impact=float(
            compression_peak if compression_at_impact is None
            else compression_at_impact),
        wall_impact_time=wall_impact_time,
        initial_mass=initial_mass, final_mass=float(mass.sum()),
        final_positions=positions.detach().clone(),
        steps_taken=step, simulated_time=elapsed,
        dt_min=dt_min, dt_max=dt_max,
        max_acoustic_courant=float(courant_peak),
        snapshots=snapshots,
    )
