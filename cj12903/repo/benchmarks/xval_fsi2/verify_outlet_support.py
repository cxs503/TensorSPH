"""Measure the WCSPH outlet stencil on an exact plug flow and a frozen FSI2 state."""
import argparse
import json
from pathlib import Path

import torch

from run_similarity_corrected import build_case
from tensorsph import droplet_impact as di
from tensorsph.fsi2_turek_hron import build_channel_walls, build_fluid_particles


def compare(case, pos, vel, mass):
    cfg = case.fluid_config()
    radius = 2 * case.h()
    length = case.channel_length
    if length - case.cylinder_x - case.cylinder_d / 2 - case.beam_length < 4 * radius:
        raise ValueError("body and outlet neighbourhoods overlap")
    walls = build_channel_walls(case, pos.device)
    side_walls = walls[walls[:, 0] < length]
    downstream = (pos[:, 0] >= length-radius) & (pos[:, 0] <= length)
    core = (pos[:, 1] >= 2*radius) & (pos[:, 1] <= case.channel_height-2*radius)
    observed = downstream & core
    if not observed.any():
        raise ValueError("outlet stencil contains no core fluid particles")
    # Mirrored fluid is a frozen zero-normal-gradient control. Extend by two
    # support radii so the neighbouring mirror particles have complete density sums.
    near = (pos[:, 0] < length) & (pos[:, 0] >= length-2*radius)
    mirror = pos[near].clone()
    mirror[:, 0] = 2*length-mirror[:, 0]
    extra = torch.cat((pos, mirror))
    configurations = (
        ("stationary_end_rows", pos, vel, mass, walls),
        ("truncated", pos, vel, mass, side_walls),
        ("reflected_fluid", extra, torch.cat((vel, vel[near])), torch.cat((mass, mass[near])), side_walls),
    )
    result = {}
    previous = None
    for name, points, speeds, masses, boundary in configurations:
        rho, pressure, acc = di.rhs(points, speeds, masses, cfg, wall=boundary, dt=case.dt())
        density = rho[:len(pos)][observed]
        p = pressure[:len(pos)][observed]
        ax = acc[:len(pos)][observed, 0]
        if previous is None:
            previous = ax
        result[name] = dict(rho_mean_kg_m3=float(density.mean()),
            rms_density_difference_from_rho0_kg_m3=float(((density-case.rho0)**2).mean().sqrt()),
            pressure_rms_Pa=float(p.square().mean().sqrt()), axial_acceleration_mean_m_s2=float(ax.mean()),
            axial_acceleration_rms_m_s2=float(ax.square().mean().sqrt()),
            rms_change_from_stationary_rows_m_s2=float((ax-previous).square().mean().sqrt()))
    return dict(particles=int(observed.sum()), kernel_radius_m=radius,
                mean_axial_velocity_m_s=float(vel[observed, 0].mean()), methods=result)


def report(checkpoint):
    blob = torch.load(checkpoint, weights_only=True, map_location="cpu")
    meta = blob["meta"]
    case = build_case(meta["dx"], meta["u_mean"], meta["c0"], meta["ratio"],
                      meta.get("ae", 5600.), meta.get("ramp_time", 1.))
    pos, mass = build_fluid_particles(case, "cpu")
    vel = torch.zeros_like(pos)
    vel[:, 0] = case.inlet_u_mean()
    saved = blob["tensors"]
    return dict(time_s=blob["time"], settings=meta, reference_density_kg_m3=case.rho0,
                plug=compare(case, pos, vel, mass),
                frozen_state=compare(case, saved["fluid_pos"], saved["fluid_vel"], saved["fluid_mass"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.checkpoint), indent=2, allow_nan=False))
