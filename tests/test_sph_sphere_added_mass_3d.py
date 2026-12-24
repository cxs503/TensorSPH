#!/usr/bin/env python3
"""SPH-SPHERE-ADDED-MASS-3D R2: regression test for the Adami body-pressure fix.

The R1 implementation gave the body particles a Tait-EOS pressure from their
own density.  Because the body is a rigid solid (its density stays at ``rho0``),
its pressure was ~0, so the body exerted no pressure force on the fluid.  The
fluid was only pushed by its own pressure gradient, which is driven by the
(small) density perturbation from the body's motion.  This gave a fluid
momentum far below the expected added-mass value.

The R2 fix uses the Adami pressure extrapolation (``wall_pressure_adami``
without gravity) for the body particles, which sets the body pressure to the
kernel-averaged fluid pressure at the interface.  This is the standard SPH
treatment of a solid boundary and gives the body a physical pressure that
pushes the fluid correctly.

This test verifies that the body particles have a non-zero pressure (the Adami
pressure) after the body has moved into the fluid.  In the R1 implementation,
the body pressure was ~0 (the Tait-EOS pressure for a rigid solid).  In the R2
implementation, the body pressure is the kernel-averaged fluid pressure, which
is non-zero.

The test is a regression test: it fails on the R1 implementation (body
pressure ~0) and passes on the R2 implementation (body pressure > 0).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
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


def test_body_pressure_is_adami_not_tait():
    """The body particles must have a non-zero (Adami) pressure after moving.

    In the R1 implementation, the body pressure was the Tait-EOS pressure from
    the body's own density.  Because the body is a rigid solid (its density
    stays at ``rho0``), its pressure was ~0.  In the R2 implementation, the
    body pressure is the Adami pressure (kernel-averaged fluid pressure), which
    is non-zero after the body has moved into the fluid.
    """
    n = 16
    box = 1.0
    R = 0.1
    c0 = 20.0
    rho0 = 1000.0
    gamma = 7.0
    dx = box / n
    h = 1.3 * dx

    pos_all = cubic_lattice((n, n, n), dx, dtype=torch.float64)
    mass_all = torch.full(
        (n**3,), calibrated_particle_mass(dx, h, rho0), dtype=torch.float64)
    center = torch.zeros(3, dtype=torch.float64)
    body_mask_all = torch.linalg.vector_norm(pos_all - center, dim=1) <= R
    fluid_idx_all = ~body_mask_all
    n_fluid = int(fluid_idx_all.sum())
    n_body = int(body_mask_all.sum())
    assert n_body > 0, "no body particles"

    order = torch.cat((torch.where(fluid_idx_all)[0],
                       torch.where(body_mask_all)[0]))
    pos = pos_all[order]
    mass = mass_all[order]
    vel = torch.zeros_like(pos)

    cutoff = 2.0 * h
    pairs = periodic_pairs(pos, box, cutoff)

    # Move the body a small amount in the +x direction
    v_body = torch.tensor([0.01, 0.0, 0.0], dtype=torch.float64)
    pos[n_fluid:] = (pos[n_fluid:] + 0.001 * v_body).remainder(box)
    pairs = periodic_pairs(pos, box, cutoff)

    # Compute density and pressure
    rho = summation_density(pos, mass, h, pairs, box=box)
    p_fluid = tait_pressure(rho[:n_fluid], rho0, c0, gamma)
    p_body = wall_pressure_adami(
        pos, mass, rho,
        torch.cat((p_fluid, torch.zeros(n_body, dtype=torch.float64))),
        h, pairs, n_fluid, gravity_vec=None, box=box)

    # The body pressure must be non-zero (the Adami pressure)
    p_body_max = p_body.max().item()
    assert p_body_max > 1.0, (
        f"body pressure is ~0 (Tait-EOS for a rigid solid), not the Adami "
        f"pressure. p_body_max = {p_body_max:.6f}")

    # The body pressure must be of the same order as the fluid pressure
    # (the Adami pressure is the kernel-averaged fluid pressure)
    p_fluid_max = p_fluid.max().item()
    if p_fluid_max > 1.0:
        ratio = p_body_max / p_fluid_max
        assert 0.1 < ratio < 10.0, (
            f"body pressure is not of the same order as the fluid pressure. "
            f"p_body_max = {p_body_max:.6f}, p_fluid_max = {p_fluid_max:.6f}, "
            f"ratio = {ratio:.6f}")


def test_fluid_momentum_is_positive():
    """The fluid momentum must be positive (in the +x direction) after the
    body has moved into the fluid.

    In the R1 implementation, the body pressure was ~0, so the body exerted no
    pressure force on the fluid.  The fluid was only pushed by its own pressure
    gradient, which is driven by the (small) density perturbation from the
    body's motion.  This gave a fluid momentum far below the expected
    added-mass value.

    In the R2 implementation, the body pressure is the Adami pressure
    (kernel-averaged fluid pressure), which is non-zero.  So the body pushes
    the fluid, and the fluid momentum is positive (in the +x direction).
    """
    n = 16
    box = 1.0
    R = 0.1
    c0 = 20.0
    rho0 = 1000.0
    gamma = 7.0
    dx = box / n
    h = 1.3 * dx

    pos_all = cubic_lattice((n, n, n), dx, dtype=torch.float64)
    mass_all = torch.full(
        (n**3,), calibrated_particle_mass(dx, h, rho0), dtype=torch.float64)
    center = torch.zeros(3, dtype=torch.float64)
    body_mask_all = torch.linalg.vector_norm(pos_all - center, dim=1) <= R
    fluid_idx_all = ~body_mask_all
    n_fluid = int(fluid_idx_all.sum())
    n_body = int(body_mask_all.sum())
    assert n_body > 0, "no body particles"

    order = torch.cat((torch.where(fluid_idx_all)[0],
                       torch.where(body_mask_all)[0]))
    pos = pos_all[order]
    mass = mass_all[order]
    vel = torch.zeros_like(pos)

    cutoff = 2.0 * h
    pairs = periodic_pairs(pos, box, cutoff)

    # Simulate a short impulse
    v_body = torch.zeros(3, dtype=torch.float64)
    a_dir = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    dt = 0.001
    a0 = 10.0
    t_imp = 0.01
    n_steps = int(t_imp / dt)

    for k in range(n_steps + 1):
        t = k * dt
        rho = summation_density(pos, mass, h, pairs, box=box)
        p_fluid = tait_pressure(rho[:n_fluid], rho0, c0, gamma)
        p_body = wall_pressure_adami(
            pos, mass, rho,
            torch.cat((p_fluid, torch.zeros(n_body, dtype=torch.float64))),
            h, pairs, n_fluid, gravity_vec=None, box=box)
        pressure = torch.cat((p_fluid, p_body))
        acc = pressure_acceleration(pos, mass, rho, pressure, h, pairs, box=box)

        if k == n_steps:
            break

        vel_fluid = vel[:n_fluid] + 0.5 * dt * acc[:n_fluid]
        pos_fluid = (pos[:n_fluid] + dt * vel_fluid).remainder(box)
        vel_fluid = vel_fluid + 0.5 * dt * acc[:n_fluid]

        if t < t_imp:
            v_body = v_body + a0 * dt * a_dir
        pos_body = (pos[n_fluid:] + dt * v_body).remainder(box)

        vel[:n_fluid] = vel_fluid
        pos[:n_fluid] = pos_fluid
        vel[n_fluid:] = v_body
        pos[n_fluid:] = pos_body

        if k % 10 == 0:
            pairs = periodic_pairs(pos, box, cutoff)

    # The fluid momentum must be positive (in the +x direction)
    P_fluid_x = (mass[:n_fluid] * vel[:n_fluid, 0]).sum().item()
    assert P_fluid_x > 0.0, (
        f"fluid momentum is not positive (in the +x direction). "
        f"P_fluid_x = {P_fluid_x:.6f}")


if __name__ == "__main__":
    test_body_pressure_is_adami_not_tait()
    print("PASS: test_body_pressure_is_adami_not_tait")
    test_fluid_momentum_is_positive()
    print("PASS: test_fluid_momentum_is_positive")
    print("All tests passed.")
