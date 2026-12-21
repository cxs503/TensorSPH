"""KDK (leapfrog) run_case variant for the B2 energy-conservation case.

The production ``run_case`` integrates with symplectic (semi-implicit) Euler:

    v_{n+1} = v_n + dt a(x_n, v_n);  x_{n+1} = x_n + dt v_{n+1}

Sampling the mechanical energy E at (x_n, v_n), the step changes E by the
*exact* identity (see ``diagnose_budget.py``)

    dE = dt (P_ff + P_fw + P_visc) + A1 + A2,
    A1 = 0.5 dt^2 sum m |a|^2 >= 0,  A2 = dt^2 g sum m a_y.

A1 is a systematically positive sampling artifact: the force is evaluated at
``x_n`` but acts over the displacement ``dt v_{n+1}``. It converts the acoustic
ringing of the column (driven by the uniform-density start-up, resonant with
the wall support) into secular mechanical-energy growth: the wall-support work
``P_fw`` is rectified positive and A1 adds the rest. The budget shows
A1 + P_ff ~ -1.4 J (the symplectic correction cancels) while P_fw = +12.4 J
gives the whole net growth of +11.0 J at H/dx=24.

The kick-drift-kick (KDK) leapfrog — *the* standard SPH time integrator since
Monaghan (1985, 1992) — centres the force evaluation on the drift:

    v_{n+1/2} = v_n + (dt/2) a(x_n, v_n)
    x_{n+1}   = x_n + dt v_{n+1/2}
    v_{n+1}   = v_{n+1/2} + (dt/2) a(x_{n+1}, v_{n+1/2})

The force is now evaluated at both ends of the drift, so the first-order
sampling artifact vanishes (the residual is O(dt^4) per step, and the
second-order error cancels between the two half-kicks to leading order).
The scheme is still symplectic and time-reversible; the physics (operators,
boundary, EOS, dt) is untouched — only the time discretisation order changes.

``run_case_kdk`` mirrors ``tensorsph.dam_break.run_case`` step for step (same
sampling times, same output arrays, same apply_boundary placement) and is used
by ``run_fixed.py --integrator kdk``.
"""
from __future__ import annotations

import torch

import tensorsph.dam_break as _db
from tensorsph.dam_break import front_position, make_column
from tensorsph.droplet_impact import (
    apply_boundary, next_dt, resolve_device, wall_lattice,
)
from tensorsph.neighbor_search import PairListCache


def run_case_kdk(cfg, pair_skin_factor: float | None = None,
                 snapshot_times=None):
    """Integrate the dam break with the KDK leapfrog; same outputs as run_case."""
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

    dt = cfg.dt
    elapsed = 0.0
    target_time = cfg.steps * cfg.dt
    time_tolerance = 1.0e-12 * max(1.0, target_time)
    max_steps = cfg.steps if not cfg.adaptive_dt else 4 * cfg.steps + 1000

    def measure(pos, vel):
        times.append(elapsed)
        front.append(front_position(pos, cfg))
        kinetic.append(float(0.5 * (mass[:, None] * vel.square()).sum()))
        potential.append(float((mass * cfg.gravity * pos[:, 1]).sum()))

    for step in range(max_steps + 1):
        if cache is None:
            pairs = None
        else:
            if wall is not None:
                all_positions[:fluid_count] = positions
            pairs, _ = cache.get(all_positions)
        step_dt = dt if not cfg.adaptive_dt else min(dt, target_time - elapsed)
        # --- first half kick (uses the same state the benchmark samples) ---
        _, _, acc = _db.rhs(positions, velocity, mass, cfg, pairs=pairs,
                                 wall=wall, dt=step_dt)
        if not torch.isfinite(acc).all():
            raise FloatingPointError(f"non-finite acceleration at step {step}")
        speed_now = (torch.linalg.vector_norm(velocity, dim=-1)
                     if velocity.numel() else
                     torch.zeros(0, dtype=positions.dtype, device=device))
        if speed_now.numel():
            speed_peak = torch.maximum(speed_peak, speed_now.max())
        speed_scalar = float(speed_now.max()) if speed_now.numel() else 0.0

        final = (step == cfg.steps if not cfg.adaptive_dt
                 else elapsed >= target_time - time_tolerance)
        if step % cfg.output_every == 0 or final:
            max_speed = max(max_speed, speed_scalar)
            while (snap_next < len(snap_targets)
                   and elapsed >= snap_targets[snap_next] - 1.0e-12):
                snapshots.append((elapsed, positions.detach().clone(),
                                  velocity.detach().clone()))
                snap_next += 1
            measure(positions, velocity)
        if final:
            break

        half_vel = velocity + (0.5 * step_dt) * acc
        positions = positions + step_dt * half_vel
        escaped += apply_boundary(positions, half_vel, cfg, top=top)
        # --- second half kick at the new position ---
        if cache is not None:
            all_positions[:fluid_count] = positions
            pairs, _ = cache.get(all_positions)
        density, _, acc_new = _db.rhs(positions, half_vel, mass, cfg,
                                      pairs=pairs, wall=wall, dt=step_dt)
        velocity = half_vel + (0.5 * step_dt) * acc_new
        xsph = getattr(cfg, "xsph_epsilon", 0.0)
        if xsph > 0.0 and pairs is not None and pairs.numel():
            from tensorsph.wave_flume import xsph_correction
            velocity = xsph_correction(positions, velocity, mass, density,
                                       pairs, h, xsph)

        elapsed += step_dt
        if cfg.adaptive_dt:
            dt = next_dt(cfg, dt, speed_scalar)

    from tensorsph.dam_break import DamBreakRun
    return DamBreakRun(
        times=times, front=front, kinetic_energy=kinetic,
        potential_energy=potential, mass=initial_mass, escaped=escaped,
        rebuilds=0 if cache is None else cache.rebuilds,
        max_speed=max(max_speed, float(speed_peak)),
        max_density_compression=float(compression_peak),
        compression_before_wall_impact=float(compression_peak),
        wall_impact_time=None,
        initial_mass=initial_mass, final_mass=float(mass.sum()),
        final_positions=positions.detach().clone(),
        steps_taken=step, simulated_time=elapsed,
        dt_min=cfg.dt, dt_max=cfg.dt,
        snapshots=snapshots,
    )
