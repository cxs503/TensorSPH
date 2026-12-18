"""Advance the FSI2 viscous channel operator on an exact decaying shear mode."""
import argparse
import json
import math

import torch

from run_similarity_corrected import build_case
from tensorsph import droplet_impact as di
from tensorsph.fsi2_turek_hron import _channel_lattice, build_channel_walls, channel_shear_planes
from tensorsph.lake_at_rest import periodic_pairs


def measure(dx, decay_exponent=.1, *, fitted=True, step_fraction=.2):
    if not math.isfinite(dx) or not 0 < dx <= .04 or not math.isfinite(decay_exponent) or decay_exponent <= 0:
        raise ValueError("need positive spacing <= 0.04 m and positive decay exponent")
    if not 0 < step_fraction <= .2:
        raise ValueError("diffusion step fraction must be in (0, 0.2]")
    case = build_case(dx, .2, 5., 10.)
    case.reconstruct_channel_shear = fitted
    case.fluid_wall_friction = 1.
    case.reflected_outlet = True  # Construct horizontal walls only for the periodic strip.
    case.channel_length = 8 * dx
    pos = _channel_lattice(case, torch.device("cpu"))
    wall = build_channel_walls(case, pos.device)
    planes = channel_shear_planes(case, wall, len(wall)) if fitted else None
    cfg = case.fluid_config()
    mass = pos.new_full((len(pos),), di.lattice_mass_unit(cfg))
    pairs = periodic_pairs(pos, wall, case.h(), case.channel_length)
    k = math.pi / case.channel_height
    duration = decay_exponent / (cfg.viscosity * k**2)
    steps = math.ceil(duration * cfg.viscosity / (step_fraction * dx**2))
    dt = duration / steps
    mode = .2 * torch.sin(k * pos[:, 1])
    velocity = torch.zeros_like(pos)
    velocity[:, 0] = mode

    def rhs(u, split=False):
        return di.rhs(pos, u, mass, cfg, wall=wall, pairs=pairs, wrap_width=case.channel_length,
                      wall_plane_y=planes, split=split)

    # In x-invariant unidirectional shear, advective acceleration vanishes.
    # Advance the tangential equation on fixed sites with explicit midpoint.
    for _ in range(steps):
        midpoint = velocity.clone()
        midpoint[:, 0] += .5 * dt * rhs(velocity)[2][:, 0]
        velocity[:, 0] += dt * rhs(midpoint)[2][:, 0]
    exact = mode * math.exp(-decay_exponent)
    residual = velocity[:, 0] - exact
    traction = rhs(velocity, split=True)[3]["reaction"][:, 0]
    reference = case.viscosity * .2 * k * math.exp(-decay_exponent)
    return dict(dx_m=dx, height_m=case.channel_height, fitted=fitted, duration_s=duration, steps=steps, step_fraction=step_fraction,
                relative_velocity_l2=float(torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(exact)),
                reference_traction_Pa=reference,
                bottom_traction_Pa=float(traction[wall[:, 1] < 0].sum()) / case.channel_length,
                top_traction_Pa=float(traction[wall[:, 1] > case.channel_height].sum()) / case.channel_length)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx", type=float, nargs="+", default=[.02, .0205, .01, .005])
    parser.add_argument("--step-fraction", type=float, default=.2)
    args = parser.parse_args()
    print(json.dumps([measure(dx, fitted=fitted, step_fraction=args.step_fraction) for dx in args.dx for fitted in (False, True)],
                     indent=2, allow_nan=False))
