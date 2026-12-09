#!/usr/bin/env python3
"""Diagnostic: where does the SPH Taylor-Green decay go?

Runs the 3-D Taylor-Green case with the viscous term switched off and with
the density ledger recorded, so that the error budget can be split into

* the *viscous operator* error (visible in the shear-wave case: a few per cent),
* the *pressure / convective balance* error (density noise of the Lagrangian
  particle distribution turning into a spurious pressure gradient), and
* the *time-step* error.

The script prints a table and writes a JSON file; it is a diagnostic, not the
benchmark driver.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorsph.threed.operators3 import (  # noqa: E402
    accelerations,
    summation_density,
)
from tensorsph.threed.neighbors3 import minimum_image, periodic_pairs  # noqa: E402
from tensorsph.threed.kernel3 import calibrated_particle_mass  # noqa: E402
from tensorsph.threed.solver import acoustic_dt, cubic_lattice  # noqa: E402
from tensorsph.threed.taylor_green import (  # noqa: E402
    rms_fluctuation,
    taylor_green_velocity,
)


def run(n: int, nu: float, t_end: float, courant: float, sound_speed: float,
        rho0: float, sample_every: int, box: float = 2.0 * math.pi,
        gamma: float = 7.0, h_factor: float = 1.3):
    dx = box / n
    h = h_factor * dx
    dt = acoustic_dt(dx, h, sound_speed, courant=courant)
    steps = int(math.ceil(t_end / dt))
    pos = cubic_lattice((n, n, n), dx)
    mass = torch.full((pos.shape[0],), calibrated_particle_mass(dx, h, rho0),
                      dtype=torch.float64)
    vel = taylor_green_velocity(pos)
    cutoff = 2.0 * h * 1.25
    skin = cutoff - 2.0 * h
    pairs = periodic_pairs(pos, box, cutoff)
    reference = pos.clone()

    rows = []
    for k in range(steps + 1):
        if k % sample_every == 0:
            rho = summation_density(pos, mass, h, pairs, box)
            rows.append({
                "t": k * dt,
                "rms": rms_fluctuation(vel),
                "rho_min_over_rho0": float(rho.min() / rho0),
                "rho_max_over_rho0": float(rho.max() / rho0),
                "rho_rms_dev_over_rho0": float(((rho - rho0) / rho0).pow(2).mean().sqrt()),
                "max_speed": float(vel.norm(dim=1).max()),
            })
        if k == steps:
            break
        acc, rho, pressure = accelerations(
            pos, vel, mass, h, pairs, rho0=rho0, sound_speed=sound_speed,
            gamma=gamma, viscosity=nu, box=box, renormalise=True,
            viscous_order=2)
        vel = vel + 0.5 * dt * acc
        pos = (pos + dt * vel).remainder(box)
        moved = torch.linalg.vector_norm(
            minimum_image(pos - reference, box), dim=1).max()
        if 2.0 * float(moved) > skin:
            pairs = periodic_pairs(pos, box, cutoff)
            reference = pos.clone()
        acc, rho, pressure = accelerations(
            pos, vel, mass, h, pairs, rho0=rho0, sound_speed=sound_speed,
            gamma=gamma, viscosity=nu, box=box, renormalise=True,
            viscous_order=2)
        vel = vel + 0.5 * dt * acc
    return rows, dt, steps


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--t-end", type=float, default=1.0)
    parser.add_argument("--courant", type=float, default=0.25)
    parser.add_argument("--sound-speed", type=float, default=20.0)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    torch.set_num_threads(8)
    rows, dt, steps = run(args.n, args.nu, args.t_end, args.courant,
                          args.sound_speed, 1000.0, args.sample_every)
    print("n=%d nu=%g dt=%.4e steps=%d" % (args.n, args.nu, dt, steps))
    print("%8s %12s %14s %14s %14s" % ("t", "rms", "rho_min/rho0",
                                       "rho_max/rho0", "rms dev"))
    for row in rows:
        print("%8.4f %12.6f %14.6f %14.6f %14.3e"
              % (row["t"], row["rms"], row["rho_min_over_rho0"],
                 row["rho_max_over_rho0"], row["rho_rms_dev_over_rho0"]))
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"n": args.n, "nu": args.nu, "dt": dt, "steps": steps,
             "rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
