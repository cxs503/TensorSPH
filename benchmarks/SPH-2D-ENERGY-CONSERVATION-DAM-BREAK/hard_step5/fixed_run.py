"""Energy-stable opt-in driver for the Hard-H8 dam-break benchmark.

The production :func:`tensorsph.dam_break.run_case` is left untouched.  This
module reproduces its initialisation, neighbour cache, diagnostics and output
contract, but advances the fluid with the explicit midpoint RK2 method and the
linear Monaghan artificial-viscosity term ported in ``energy_fix.py``.

Scope is deliberately narrow: fixed-step, wall-boundary dam breaks without
particle shifting or transport-velocity correction.  Unsupported combinations
raise instead of being silently ignored.
"""
from __future__ import annotations

import math

import torch

import tensorsph.dam_break as dam_break
from tensorsph.dam_break import (
    DamBreakConfig,
    DamBreakRun,
    front_position,
    make_column,
    validate_case,
)
from tensorsph.droplet_impact import apply_boundary, resolve_device, wall_lattice
from tensorsph.neighbor_search import PairListCache

from energy_fix import artificial_viscosity


def run_case_fixed(
    cfg: DamBreakConfig,
    av_alpha: float = 0.003,
    snapshot_times=None,
) -> DamBreakRun:
    """Run the B2 dam break with midpoint RK2 and opt-in artificial viscosity."""
    validate_case(cfg)
    if cfg.adaptive_dt:
        raise NotImplementedError("the Hard-H8 fixed driver uses a constant dt")
    if cfg.shift_every or cfg.tvc_every:
        raise NotImplementedError(
            "the Hard-H8 fixed driver does not enable particle shifting or TVC"
        )

    device = resolve_device(cfg.device)
    top = cfg.tank_top()
    positions, mass = make_column(cfg, device)
    wall = wall_lattice(cfg, device, top=top)
    velocity = torch.zeros_like(positions)
    initial_mass = float(mass.sum())

    h = cfg.h_factor * cfg.dx
    fluid_count = positions.shape[0]
    cache = PairListCache(
        2.0 * h, cfg.pair_skin_factor * h, fluid_count=fluid_count
    )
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
    target_time = cfg.steps * dt

    def evaluate(pos, vel, step_dt):
        all_positions[:fluid_count] = pos
        pairs, _ = cache.get(all_positions)
        density, _, acc = dam_break.rhs(
            pos, vel, mass, cfg, pairs=pairs, wall=wall, dt=step_dt
        )
        if not torch.isfinite(acc).all():
            raise FloatingPointError("non-finite acceleration in Hard-H8 fixed run")
        return density, acc

    with artificial_viscosity(av_alpha):
        for step in range(cfg.steps + 1):
            density, acc = evaluate(positions, velocity, dt)
            compression_peak = torch.maximum(
                compression_peak,
                density.max().double() / cfg.rho0 - 1.0,
            )
            speed_now = torch.linalg.vector_norm(velocity, dim=-1)
            speed_scalar = float(speed_now.max()) if speed_now.numel() else 0.0
            speed_peak = torch.maximum(speed_peak, speed_now.max())
            courant_peak = torch.maximum(
                courant_peak,
                torch.tensor(
                    dt * (cfg.sound_speed + speed_scalar) / h,
                    dtype=torch.float64,
                    device=device,
                ),
            )
            if wall_impact_time is None and float(positions[:, 0].max()) >= impact_limit:
                wall_impact_time = elapsed
                compression_at_impact = float(compression_peak)

            final = step == cfg.steps
            if step % cfg.output_every == 0 or final:
                max_speed = max(max_speed, speed_scalar)
                times.append(elapsed)
                front.append(front_position(positions, cfg))
                while (
                    snap_next < len(snap_targets)
                    and elapsed >= snap_targets[snap_next] - 1.0e-12
                ):
                    snapshots.append(
                        (
                            elapsed,
                            positions.detach().clone(),
                            velocity.detach().clone(),
                        )
                    )
                    snap_next += 1
                kinetic.append(float(0.5 * (mass[:, None] * velocity.square()).sum()))
                potential.append(float((mass * cfg.gravity * positions[:, 1]).sum()))

            if final:
                break

            # Explicit midpoint RK2 for x' = v, v' = a(x, v).
            velocity_mid = velocity + 0.5 * dt * acc
            positions_mid = positions + 0.5 * dt * velocity
            _, acc_mid = evaluate(positions_mid, velocity_mid, dt)
            velocity = velocity + dt * acc_mid
            positions = positions + dt * velocity_mid
            escaped += apply_boundary(positions, velocity, cfg, top=top)
            elapsed += dt

    if not math.isclose(elapsed, target_time, rel_tol=0.0, abs_tol=1.0e-12):
        raise RuntimeError(
            f"Hard-H8 fixed driver stopped at t={elapsed:g}, expected {target_time:g}"
        )

    return DamBreakRun(
        times=times,
        front=front,
        kinetic_energy=kinetic,
        potential_energy=potential,
        mass=initial_mass,
        escaped=escaped,
        rebuilds=cache.rebuilds,
        max_speed=max(max_speed, float(speed_peak)),
        max_density_compression=float(compression_peak),
        compression_before_wall_impact=float(
            compression_peak if compression_at_impact is None else compression_at_impact
        ),
        wall_impact_time=wall_impact_time,
        initial_mass=initial_mass,
        final_mass=float(mass.sum()),
        final_positions=positions.detach().clone(),
        steps_taken=step,
        simulated_time=elapsed,
        dt_min=dt,
        dt_max=dt,
        max_acoustic_courant=float(courant_peak),
        snapshots=snapshots,
    )
