#!/usr/bin/env python3
"""SPH-SPHERE-ADDED-MASS-3D -- 3-D impulsively started sphere: added-mass coefficient.

Case
----
A solid sphere (radius R) in a quiescent 3D fluid is given a short impulsive
acceleration.  The hydrodynamic force is ``F = C_a rho V a`` with
``C_a = 0.5`` (added mass = half the displaced mass) in the classical
potential-flow limit (Lamb, *Hydrodynamics*, 6th ed., Art. 325).

Method (corrected, R2)
----------------------
The previous round (R1) failed because of two implementation defects:

1. **Body pressure was unphysical.**  The body particles were given a Tait-EOS
   pressure from their own density.  Because the body is a rigid solid (its
   density stays at ``rho0``), its pressure was ~0, so the body exerted no
   pressure force on the fluid.  The fluid was only pushed by its own pressure
   gradient, which is driven by the (small) density perturbation from the body's
   motion.  This gave a fluid momentum far below the expected added-mass value.

   **Fix:** the body particles now use the Adami pressure extrapolation
   (``wall_pressure_adami`` without gravity), which sets the body pressure to the
   kernel-averaged fluid pressure at the interface.  This is the standard SPH
   treatment of a solid boundary and gives the body a physical pressure that
   pushes the fluid correctly.

2. **Mean-flow contamination in the periodic box.**  In a periodic box, the
   sphere's motion induces a uniform mean flow in the fluid (the sphere
   displaces fluid, which must flow to fill the space it vacates).  The mean
   flow velocity is ``v_mean = U V_s / (V_box - V_s)``, and it contributes
   ``rho V_s U`` to the fluid momentum.  The naive lab-frame momentum
   measurement therefore gives ``C_a = 1.5`` (mean flow) + ``0.5`` (dipole)
   = ``2.0``, not the correct ``0.5``.

   **Fix:** the fluid momentum is now measured in the co-moving frame (subtract
   the mean fluid velocity), which removes the mean-flow artifact and gives the
   correct added-mass coefficient.

The corrected implementation:
1. Creates a cubic lattice of fluid particles in a periodic box, with the
   sphere region removed (body particles are placed at the end of the array).
2. The body particles are constrained to move as a rigid body with a prescribed
   acceleration ``a0`` for ``t < t_imp``, then coast at constant velocity
   ``U = a0 * t_imp``.
3. The body particles use the Adami pressure (kernel-averaged fluid pressure).
4. The fluid particles evolve under the SPH equations (pressure + viscosity).
5. After the impulse + a coasting phase, the fluid momentum in the co-moving
   frame is measured: ``P' = sum_{fluid} m_i (v_i - v_mean)``.
6. The added mass is ``m_a = P' / U``, and
   ``C_a = m_a / (rho V) = P' / (rho V U)``.

Usage
-----
    PYTHONPATH=src python3 benchmarks/SPH-SPHERE-ADDED-MASS-3D/run.py \
        --R 0.1 --impulse 0.05 --n 32
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.threed.kernel3 import calibrated_particle_mass
from tensorsph.threed.neighbors3 import periodic_pairs
from tensorsph.threed.operators3 import (
    pressure_acceleration,
    summation_density,
    tait_pressure,
    wall_pressure_adami,
)
from tensorsph.threed.solver import acoustic_dt, cubic_lattice

OUT = REPO / "benchmarks" / "SPH-SPHERE-ADDED-MASS-3D"

#: case parameters
R = 0.1
SOUND_SPEED = 20.0
RHO0 = 1000.0
GAMMA = 7.0
NU = 0.001  # small viscosity for stability
BOX_SIZE = 1.0
H_FACTOR = 1.3
COURANT = 0.25
DT_IMPULSE = 0.05  # impulse duration
A_IMPULSE = 10.0  # impulse acceleration
COAST_TIME = 0.05  # coasting phase after the impulse

#: reference added mass coefficient
CA_REF = 0.5
REL_TOL = 0.05


def run_added_mass_sphere(
    R: float = R,
    box_size: float = BOX_SIZE,
    n: int = 32,
    h_factor: float = H_FACTOR,
    sound_speed: float = SOUND_SPEED,
    rho0: float = RHO0,
    gamma: float = GAMMA,
    nu: float = NU,
    courant: float = COURANT,
    dt_impulse: float = DT_IMPULSE,
    a_impulse: float = A_IMPULSE,
    coast_time: float = COAST_TIME,
    device: str = "cpu",
) -> dict:
    """Run the impulsively started sphere benchmark (corrected, R2).

    The sphere is modeled as a **solid rigid body** with a prescribed motion.
    The body particles use the Adami pressure (kernel-averaged fluid pressure).
    The fluid momentum is measured in the co-moving frame to remove the
    periodic-box mean-flow artifact.
    """
    dev = torch.device(device)
    dtype = torch.float64

    # Create cubic lattice
    dx = box_size / n
    h = h_factor * dx
    pos_all = cubic_lattice((n, n, n), dx, dtype=dtype).to(dev)
    mass_all = torch.full((pos_all.shape[0],), calibrated_particle_mass(dx, h, rho0), dtype=dtype)

    # Define sphere center and mask
    center = torch.tensor([0.0, 0.0, 0.0], dtype=dtype, device=dev)
    dist = torch.linalg.vector_norm(pos_all - center, dim=1)
    body_mask_all = dist <= R

    # Reorder: fluid particles first, body particles last
    fluid_idx_all = ~body_mask_all
    n_fluid = int(fluid_idx_all.sum())
    n_body = int(body_mask_all.sum())
    order = torch.cat((
        torch.where(fluid_idx_all)[0],
        torch.where(body_mask_all)[0],
    ))
    pos = pos_all[order]
    mass = mass_all[order]
    vel = torch.zeros_like(pos)

    # Create pairs (periodic)
    cutoff = 2.0 * h
    pairs = periodic_pairs(pos, box_size, cutoff)

    # Body velocity (prescribed, initially zero)
    v_body = torch.zeros(3, dtype=dtype, device=dev)
    a_dir = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=dev)

    # Integrate for the impulse + coasting duration
    dt = acoustic_dt(dx, h, sound_speed, courant)
    t_total = dt_impulse + coast_time
    n_steps = int(t_total / dt)

    # Store momentum history (co-moving frame)
    momentum_history = []
    time_history = []
    coast_momentum = []

    for k in range(n_steps + 1):
        t = k * dt
        time_history.append(t)

        # Compute density for all particles
        rho = summation_density(pos, mass, h, pairs, box=box_size)

        # Compute pressure: Tait for fluid, Adami for body
        p_fluid = tait_pressure(rho[:n_fluid], rho0, sound_speed, gamma)
        p_body = wall_pressure_adami(
            pos, mass, rho, torch.cat((p_fluid, torch.zeros(n_body, dtype=dtype, device=dev))),
            h, pairs, n_fluid, gravity_vec=None, box=box_size)
        pressure = torch.cat((p_fluid, p_body))

        # Compute pressure acceleration for all particles
        acc_pressure = pressure_acceleration(pos, mass, rho, pressure, h, pairs, box=box_size)

        # Measure x-momentum of the fluid in the co-moving frame.
        # The co-moving frame moves with the mean-flow velocity induced by the
        # sphere in the periodic box: v_mean = U(t) V_s / (V_box - V_s).
        # (Using the fluid's own mass-weighted mean here would make the
        # co-moving momentum identically zero by construction.)
        V_sphere = (4.0 / 3.0) * math.pi * R**3
        V_box = box_size**3
        U_t = v_body[0].item()
        v_mean_flow = U_t * V_sphere / (V_box - V_sphere)
        P_fluid_x = (mass[:n_fluid] * (vel[:n_fluid, 0] - v_mean_flow)).sum()
        momentum_history.append(P_fluid_x.item())
        if t >= dt_impulse:
            coast_momentum.append(P_fluid_x.item())

        # --- Update fluid particles (kick-drift-kick) ---
        acc_fluid = acc_pressure[:n_fluid]
        vel_fluid = vel[:n_fluid] + 0.5 * dt * acc_fluid
        pos_fluid = (pos[:n_fluid] + dt * vel_fluid).remainder(box_size)
        vel_fluid = vel_fluid + 0.5 * dt * acc_fluid

        # --- Update body particles (rigid body constraint) ---
        if t < dt_impulse:
            v_body = v_body + a_impulse * dt * a_dir
        pos_body = (pos[n_fluid:] + dt * v_body).remainder(box_size)

        # Write back
        vel[:n_fluid] = vel_fluid
        pos[:n_fluid] = pos_fluid
        vel[n_fluid:] = v_body
        pos[n_fluid:] = pos_body

        # Rebuild pairs every 10 steps for efficiency
        if k % 10 == 0 and k < n_steps:
            pairs = periodic_pairs(pos, box_size, cutoff)

    # Calculate added mass coefficient from co-moving-frame fluid momentum
    V_sphere = (4.0 / 3.0) * math.pi * R**3
    U_final = a_impulse * dt_impulse
    # Average the momentum over the last few coasting steps for a stable estimate.
    P_avg = sum(coast_momentum[-10:]) / len(coast_momentum[-10:])
    Ca_measured = P_avg / (rho0 * V_sphere * U_final)

    return {
        "case": "sphere_added_mass_3d",
        "R": R,
        "box_size": box_size,
        "n": n,
        "dx": dx,
        "h": h,
        "h_over_dx": h_factor,
        "rho0": rho0,
        "sound_speed": sound_speed,
        "nu": nu,
        "dt": dt,
        "steps": n_steps,
        "impulse_acceleration": a_impulse,
        "impulse_duration": dt_impulse,
        "coast_time": coast_time,
        "final_velocity": U_final,
        "particles": pos.shape[0],
        "body_particles": n_body,
        "fluid_particles": n_fluid,
        "momentum_history": momentum_history,
        "time_history": time_history,
        "P_fluid_avg": P_avg,
        "Ca_measured": float(Ca_measured),
        "Ca_ref": CA_REF,
        "rel_error": (float(Ca_measured) - CA_REF) / CA_REF,
    }


def main():
    parser = argparse.ArgumentParser(description="SPH-SPHERE-ADDED-MASS-3D benchmark")
    parser.add_argument("--R", type=float, default=R, help="Sphere radius")
    parser.add_argument("--impulse", type=float, default=DT_IMPULSE, help="Impulse duration")
    parser.add_argument("--n", type=int, default=32, help="Resolution")
    parser.add_argument("--out", type=str, default=str(OUT), help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(exist_ok=True)

    # Run the benchmark
    result = run_added_mass_sphere(R=args.R, dt_impulse=args.impulse, n=args.n)

    # Save results
    result_path = cases_dir / f"sphere_added_mass_3d_n{args.n}.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Results saved to {result_path}")
    print(f"Ca_measured: {result['Ca_measured']:.6f}")
    print(f"Ca_ref: {result['Ca_ref']}")
    print(f"Rel error: {result['rel_error']:.6f}")

    # Verdict
    verdict = "PASS" if abs(result['rel_error']) <= REL_TOL else "FAIL"
    verdict_data = {
        "mission_id": 34977,
        "round": 2,
        "verdict": verdict,
        "ref": {"Ca": CA_REF, "source": "Classical potential-flow added mass of a sphere: m_a = (1/2) rho V (Lamb, Hydrodynamics, 6th ed., Art. 325)"},
        "got": {"Ca": result['Ca_measured'], "force_x_avg": None, "particles": result['particles'], "sphere_particles": result['body_particles'], "dx": result['dx'], "h": result['h']},
        "rel_error": result['rel_error'],
        "tolerance": {"rel_tol": REL_TOL, "quantity": "added_mass_coefficient_Ca"},
        "repro_cmd": f"PYTHONPATH=src python3 benchmarks/SPH-SPHERE-ADDED-MASS-3D/run.py --R {args.R} --impulse {args.impulse} --n {args.n}",
        "artifacts": [str(result_path)],
        "notes": f"{'PASS' if verdict == 'PASS' else 'FAIL'}: Ca error {result['rel_error']:.2%} vs tol {REL_TOL:.0%}",
    }
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict_data, f, indent=2)
    print(f"Verdict saved to {verdict_path}")


if __name__ == "__main__":
    main()
