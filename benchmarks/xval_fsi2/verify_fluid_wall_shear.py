"""Compare the FSI2 fluid pair reaction with the exact Couette wall traction."""
import argparse
import json
import math

import torch

from cases import couette_shear
from run_similarity_corrected import build_case
from tensorsph import droplet_impact as di
from tensorsph.fsi2_turek_hron import build_channel_walls


def measure(dx):
    if not math.isfinite(dx) or not 0 < dx <= .025:
        raise ValueError("the Couette fixture needs at least eight fluid rows across the 0.2 m gap")
    case = build_case(dx, .2, 5., 10.)
    case.channel_length, case.channel_height = 1., .2
    speed = .2
    field = couette_shear(dx, gap=case.channel_height, length=case.channel_length,
                          speed=speed, mu=case.viscosity)
    pos, vel = field.pos_fluid, field.vel_fluid
    walls = build_channel_walls(case, pos.device)
    bottom = walls[:, 1] < 0
    observed = bottom & (walls[:, 0] >= .25) & (walls[:, 0] < .75)
    # The full tributary width of the observed columns is an integer multiple of dx.
    width = len(torch.unique(walls[observed, 0])) * dx
    analytical = float(field.reference_force[0]) / case.channel_length
    rows = []
    for quadrature in ("channel", "half_cell", "linear_ghost"):
        wall = walls.clone()
        wall_vel = torch.zeros_like(wall)
        wall_vel[walls[:, 1] > case.channel_height, 0] = speed
        if quadrature != "channel":
            wall[bottom, 1] += .5*dx
            wall[walls[:, 1] > case.channel_height, 1] -= .5*dx
        if quadrature == "linear_ghost":
            wall_vel[bottom, 0] = wall[bottom, 1]*speed/case.channel_height
            top = walls[:, 1] > case.channel_height
            wall_vel[top, 0] = wall[top, 1]*speed/case.channel_height
        for friction in (0., .5, 1.):
            case.fluid_wall_friction = friction
            cfg = case.fluid_config()
            mass = pos.new_full((len(pos),), di.lattice_mass_unit(cfg))
            _, _, _, forces = di.rhs(pos, vel, mass, cfg, wall=wall, wall_vel=wall_vel, split=True)
            traction = float(forces["reaction"][observed, 0].sum()) / width
            rows.append(dict(wall_quadrature=quadrature, fluid_wall_friction=friction,
                             traction_Pa=traction, relative_error=traction/analytical-1))
    return dict(dx_m=dx, gap_m=case.channel_height, speed_m_s=speed, observed_width_m=width,
                reference_traction_Pa=analytical, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx", type=float, nargs="+", default=[.02, .01, .005])
    args = parser.parse_args()
    print(json.dumps([measure(dx) for dx in args.dx], indent=2, allow_nan=False))
