"""Measure departure from uniform, stationary fluid in the FSI2 channel interior."""
import argparse
import json

import torch

from run_similarity_corrected import build_case
from tensorsph import droplet_impact as di
from tensorsph.fsi2_turek_hron import build_channel_walls, build_fluid_particles, channel_shear_planes


def measure(dx, *, shear=False):
    case = build_case(dx, .2, 5., 10.)
    case.fluid_wall_friction = 1.
    rows = []
    reactions = []
    for fitted in (False, True):
        case.reconstruct_channel_shear = fitted
        pos, mass = build_fluid_particles(case, torch.device("cpu"))
        # The sampled slab is clear of the obstacle and open ends by several supports.
        slab = (pos[:, 0] > .9) & (pos[:, 0] < 1.1)
        walls = build_channel_walls(case, pos.device)
        planes = channel_shear_planes(case, walls, len(walls)) if fitted else None
        rho, pressure, acc = di.rhs(pos, torch.zeros_like(pos), mass, case.fluid_config(),
                                    wall=walls, wall_plane_y=planes)
        for side, distance in (("bottom", pos[:, 1]), ("top", case.channel_height - pos[:, 1])):
            nearest = slab & (distance == distance[slab].min())
            rows.append(dict(fitted=fitted, side=side, clearance_m=float(distance[nearest][0]),
                             density_kg_m3=float(rho[nearest].mean()),
                             pressure_Pa=float(pressure[nearest].mean()),
                             acceleration_y_m_s2=float(acc[nearest, 1].mean())))
        if shear:
            z = pos[:, 1] / case.channel_height
            speed = .2
            for profile in ("couette", "poiseuille"):
                vel = torch.zeros_like(pos)
                wall_vel = torch.zeros_like(walls)
                if profile == "couette":
                    vel[:, 0] = speed * z
                    wall_vel[walls[:, 1] > case.channel_height, 0] = speed
                else:
                    vel[:, 0] = 4 * speed * z * (1 - z)
                _, _, _, loads = di.rhs(pos, vel, mass, case.fluid_config(), wall=walls,
                                        wall_vel=wall_vel, wall_plane_y=planes, split=True)
                for side in ("bottom", "top"):
                    mask = walls[:, 1] < 0 if side == "bottom" else walls[:, 1] > case.channel_height
                    mask &= (walls[:, 0] > .9) & (walls[:, 0] < 1.1)
                    width = torch.unique(walls[mask, 0]).numel() * dx
                    multiplier = 4 if profile == "poiseuille" else (1 if side == "bottom" else -1)
                    reference = multiplier * case.viscosity * speed / case.channel_height
                    traction = float(loads["reaction"][mask, 0].sum()) / width
                    reactions.append(dict(fitted=fitted, profile=profile, side=side, width_m=width,
                                          reference_Pa=reference, traction_Pa=traction,
                                          relative_error=traction/reference - 1))
    return dict(dx_m=dx, channel_height_m=case.channel_height, rows=rows, **({"shear_reactions": reactions} if shear else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx", type=float, nargs="+", default=[.02, .0205, .01])
    parser.add_argument("--shear", action="store_true", help="also sample both walls on exact velocity profiles")
    args = parser.parse_args()
    print(json.dumps([measure(dx, shear=args.shear) for dx in args.dx], indent=2, allow_nan=False))
