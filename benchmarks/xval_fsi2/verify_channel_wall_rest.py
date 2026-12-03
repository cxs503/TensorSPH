"""Measure departure from uniform, stationary fluid in the FSI2 channel interior."""
import argparse
import json

import torch

from run_similarity_corrected import build_case
from tensorsph import droplet_impact as di
from tensorsph.fsi2_turek_hron import build_channel_walls, build_fluid_particles, channel_shear_planes


def measure(dx):
    case = build_case(dx, .2, 5., 10.)
    case.fluid_wall_friction = 1.
    rows = []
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
    return dict(dx_m=dx, channel_height_m=case.channel_height, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx", type=float, nargs="+", default=[.02, .0205, .01])
    args = parser.parse_args()
    print(json.dumps([measure(dx) for dx in args.dx], indent=2, allow_nan=False))
