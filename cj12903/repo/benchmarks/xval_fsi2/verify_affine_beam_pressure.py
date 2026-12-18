"""Compare reconstructed pressure, resultant and clamp moment to a piecewise affine strip."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorsph.fsi2_turek_hron import (
    FSI2Case, beam_boundary_geometry, beam_initial_nodes, boundary_force_from_pressure,
    boundary_pressure_from_fluid, boundary_pressure_from_fluid_linear_exact,
)
from tensorsph.neighbor_search import cell_linked_pairs


def measure(dx, angle):
    case = FSI2Case(dx=dx, trapezoidal_beam_traction=True)
    theta = math.radians(angle)
    tangent = torch.tensor([math.cos(theta), math.sin(theta)], dtype=torch.float64)
    normal = torch.tensor([-math.sin(theta), math.cos(theta)], dtype=torch.float64)
    nodes = beam_initial_nodes(case, torch.device("cpu"))
    origin = nodes[0].clone()
    nodes = origin + (nodes[:, :1] - origin[0]) * tangent
    wall, normals, _, weights = beam_boundary_geometry(nodes, case)
    s = (wall - origin) @ tangent
    top = normals @ normal > 0.
    surface = torch.where(top, 2. + 4.*s, -1. - 2.*s)
    gradient = torch.where(top, 6., -3.).to(surface)
    offsets = (0.25*dx, 0.75*dx)
    pos = torch.cat([wall + d*normals for d in offsets])
    pressure = torch.cat([surface + d*gradient for d in offsets])
    pairs = cell_linked_pairs(torch.cat([pos,wall]), 2.*case.h())
    length = case.beam_length
    exact_force = -(3.*length + 3.*length**2) * normal
    exact_moment = -(1.5*length**2 + 2.*length**3)
    spacing = length / (wall.shape[0]//2 - 1)
    rows = []
    for mode in ("sided_mean", "all_affine", "sided_affine"):
        if mode == "sided_mean":
            p, support = boundary_pressure_from_fluid(
                pos, pressure, wall, 0, pairs, case.h(), normals=normals, fluid_side_only=True)
        else:
            p, support = boundary_pressure_from_fluid_linear_exact(
                pos, pressure, wall, 0, len(wall), pairs, case.h(),
                outward_normals=normals if mode == "sided_affine" else None)
        if not torch.all(support > 0.):
            raise ValueError("empty pressure support in the manufactured strip")
        loads = boundary_force_from_pressure(p, normals, weights)
        force = loads.sum(dim=0)
        x, y = (wall-origin).unbind(dim=1)
        moment = float((x*loads[:,1] - y*loads[:,0]).sum())
        rows.append(dict(mode=mode, dx_m=dx, angle_deg=angle, station_spacing_m=spacing,
                         peak_wall_pressure_error_pa=float((p-surface).abs().max()),
                         force_n_m=force.tolist(), exact_force_n_m=exact_force.tolist(),
                         force_relative_error=float((force-exact_force).norm()/exact_force.norm()),
                         clamp_moment_nm_per_m=moment, exact_moment_nm_per_m=exact_moment,
                         trapezoidal_moment_nm_per_m=exact_moment-length*spacing**2))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = [row for dx in (.04,.02,.01,.005) for angle in (0.,37.,90.) for row in measure(dx,angle)]
    if args.check_against and rows != json.loads(args.check_against.read_bytes()):
        raise ValueError("affine strip replay differs from archive")
    print(json.dumps(rows, indent=2, allow_nan=False))
