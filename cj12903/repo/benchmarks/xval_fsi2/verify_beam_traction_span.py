"""Integrate one-sided affine pressures along a rotated FSI2 beam of known span."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorsph.fsi2_turek_hron import (
    FSI2Case, beam_boundary_geometry, beam_initial_nodes, boundary_force_from_pressure,
)


def measure():
    rows = []
    for dx in (.175, .04, .02, .01):
        for angle in (0., 37.):
            theta = math.radians(angle)
            tangent = torch.tensor([math.cos(theta), math.sin(theta)], dtype=torch.float64)
            normal = torch.tensor([-math.sin(theta), math.cos(theta)], dtype=torch.float64)
            for trapezoidal in (False, True):
                case = FSI2Case(dx=dx, trapezoidal_beam_traction=trapezoidal)
                nodes = beam_initial_nodes(case, torch.device("cpu"))
                nodes = nodes[:1] + (nodes[:, :1] - nodes[0, 0]) * tangent
                face, normals, _, weights = beam_boundary_geometry(nodes, case)
                upper, lower = face.chunk(2)
                s = (upper - upper[0]) @ tangent
                for slope in (0., 3.):
                    # Apply 2 Pa plus slope*s to the upper face and zero to the lower.
                    pressure = torch.cat((2. + slope*s, torch.zeros_like(lower[:, 0])))
                    force = boundary_force_from_pressure(pressure, normals, weights).sum(0)
                    length = case.beam_length
                    exact = -(2.*length + .5*slope*length**2)*normal
                    error = torch.linalg.vector_norm(force-exact)/torch.linalg.vector_norm(exact)
                    rows.append(dict(dx_m=dx, angle_deg=angle, stations_per_face=len(s),
                                     trapezoidal=trapezoidal, slope_pa_m=slope,
                                     force_n_m=force.tolist(), reference_n_m=exact.tolist(),
                                     relative_force_error=float(error)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        archived = json.loads(args.check_against.read_text())
        for current, expected in zip(rows, archived, strict=True):
            if current.keys() != expected.keys():
                raise ValueError("different archived fields")
            for key in current:
                torch.testing.assert_close(torch.as_tensor(current[key], dtype=torch.float64),
                                           torch.as_tensor(expected[key], dtype=torch.float64),
                                           rtol=1e-12, atol=1e-13)
    print(json.dumps(rows, indent=2, allow_nan=False))
