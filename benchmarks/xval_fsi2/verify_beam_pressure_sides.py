"""Verify a thin beam pressure jump and compare the matched 240-step FSI2 startup."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import build_case
from tensorsph.fsi2_strong_coupling import run_fsi2_strong
from tensorsph.fsi2_turek_hron import (
    FSI2Case, beam_boundary_geometry, beam_initial_nodes, boundary_force_from_pressure,
    boundary_pressure_from_fluid,
)
from tensorsph.neighbor_search import cell_linked_pairs


def strip(dx, angle):
    theta = math.radians(angle)
    tangent = torch.tensor((math.cos(theta), math.sin(theta)), dtype=torch.float64)
    normal = torch.tensor((-math.sin(theta), math.cos(theta)), dtype=torch.float64)
    case = FSI2Case(dx=dx, trapezoidal_beam_traction=True)
    nodes = beam_initial_nodes(case, torch.device("cpu"))
    nodes = nodes[:1] + (nodes[:, :1] - nodes[0, 0]) * tangent
    wall, normals, _, weights = beam_boundary_geometry(nodes, case)
    distance = dx / 4.
    pos = wall + distance * normals
    signed = normals @ normal
    pressure = torch.where(signed > 0, 2., -1.).to(torch.float64)
    exact = -3. * case.beam_length * normal
    pairs = cell_linked_pairs(torch.cat([pos,wall]), 2*case.h())
    rows = []
    for sided in (False, True):
        p, w = boundary_pressure_from_fluid(pos, pressure, wall, 0, pairs, case.h(),
                                             normals=normals, fluid_side_only=sided)
        force = boundary_force_from_pressure(p, normals, weights).sum(0)
        if not (w > 0.).all():
            raise ValueError("a manufactured face has no support")
        rows.append(dict(fluid_side_only=sided, dx_m=dx, angle_deg=angle, sample_offset_m=distance,
                         peak_pressure_error_pa=float((p-pressure).abs().max()),
                         force_n_m=force.tolist(), reference_n_m=exact.tolist(),
                         relative_force_error=float(torch.linalg.vector_norm(force-exact)/torch.linalg.vector_norm(exact))))
    return rows


def startup(archive):
    result = []
    with np.load(archive/"reflected-half-clamp-dx001-25s.npz", allow_pickle=False) as ref:
        for sided in (False, True):
            case = build_case(.01,.2,5.,10.,1400.,10.)
            case.half_cell_clamp = case.reflected_outlet = True
            case.fluid_side_beam_pressure = sided
            _, run = run_fsi2_strong(case,240,interface_solver="aitken",max_iter=6,tol=1e-3)
            if run["n_steps"] != 240:
                raise ValueError("startup ended prematurely")
            h = run["history"]
            for k in ("t","lift","tip_y","beam_bottom_clearance_m","beam_top_clearance_m"):
                if not sided:
                    np.testing.assert_allclose(h[k], ref[k][:240], rtol=0., atol=1e-13)
            lift = np.asarray(h["lift"])
            result.append(dict(fluid_side_only=sided, end_s=h["t"][-1],
                               tip_y_m=h["tip_y"][-1], peak_beam_pressure_lift_n_m=float(abs(lift).max()),
                               max_lift_difference_to_archived_n_m=float(abs(lift-ref["lift"][:240]).max()),
                               unconverged_samples=int(np.count_nonzero(np.asarray(h["coupling_converged"]) == 0))))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    rows = [r for dx in (.04,.02,.01,.005) for angle in (0.,37.,90.) for r in strip(dx,angle)]
    result = dict(manufactured=rows,startup=startup(args.assets))
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("pressure-side replay differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
