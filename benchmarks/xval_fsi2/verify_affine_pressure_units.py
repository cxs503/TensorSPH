"""Measure affine pressure recovery on an exterior SPH cloud around the FSI2 cylinder."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorsph.fsi2_turek_hron import (
    FSI2Case, boundary_pressure_from_fluid_linear_exact, boundary_force_from_pressure,
    cylinder_surface_geometry,
)
from tensorsph.neighbor_search import cell_linked_pairs


def measure(dx, length_unit):
    case = FSI2Case(dx=dx)
    wall, normal, arc = cylinder_surface_geometry(case)
    radius, h = case.cylinder_d/2, case.h()
    width = radius + 3*h
    axis = torch.arange(-width,width+dx,dx,dtype=wall.dtype)
    x,y = torch.meshgrid(axis,axis,indexing="xy")
    relative = torch.stack((x.flatten(),y.flatten()),dim=1)
    fluid = relative[relative.norm(dim=1)>radius+.5*dx] + wall.new_tensor([case.cylinder_x,case.cylinder_y])
    gradient = wall.new_tensor([2.,-3.])
    pressure = 1. + fluid @ gradient
    pairs = cell_linked_pairs(torch.cat((fluid,wall)),2*h)
    p,weight = boundary_pressure_from_fluid_linear_exact(fluid/length_unit,pressure,
                                wall/length_unit,0,len(wall),pairs,h/length_unit)
    # Physical normals and arc weights put the resulting load in N/m.
    force = boundary_force_from_pressure(p,normal,arc).sum(0)
    expected = -math.pi*radius**2*gradient
    return dict(dx_m=dx,length_unit_m=length_unit,stations=len(wall),
                covered=int(torch.count_nonzero(weight)),max_pressure_error_pa=float((p-(1.+wall@gradient)).abs().max()),
                force_n_m=force.tolist(),analytic_force_n_m=expected.tolist(),
                relative_force_error=float((force-expected).norm()/expected.norm()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=[measure(dx,u) for dx in (.04,.02,.01) for u in (2.**-12,1.,2.**12)]
    if args.check_against:
        for row,expected in zip(result,json.loads(args.check_against.read_text()),strict=True):
            if row.keys() != expected.keys():
                raise ValueError("archive has different quantities")
            for key in row:
                torch.testing.assert_close(torch.tensor(row[key],dtype=torch.float64),
                                           torch.tensor(expected[key],dtype=torch.float64),rtol=1e-8,atol=1e-12)
    print(json.dumps(result,indent=2,allow_nan=False))
