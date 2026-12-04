"""Compare exposed-end particle reconstruction and nodal loads with independent line quadrature."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorsph.fsi2_turek_hron import FSI2Case, add_exposed_tip_pressure, beam_boundary_geometry, beam_initial_nodes, integrate_beam_face_pressure
from tensorsph.neighbor_search import cell_linked_pairs


def measure(case, nodes):
    faces, _, _, _ = beam_boundary_geometry(nodes, case)
    upper, lower = faces.reshape(2,-1,2)[:, -1]
    edge = lower-upper
    length = torch.linalg.vector_norm(edge)
    transverse = edge / length
    outward = torch.stack((-transverse[1], transverse[0]))
    mid = (upper+lower)/2
    # The tip has a different outward normal than either adjacent side.
    # Deliberately corrupt all samples behind it to test the side selection.
    particles = torch.stack([mid + case.h()*(x*outward + y*transverse)
                             for x in (-.4,.2,.6,.9) for y in (-.8,0.,.8)])
    pressures = 10. + 5*particles[:, 0] - 3*particles[:, 1]
    pressures[(particles-mid) @ outward < 0.] += 1000.
    wall = torch.cat((nodes[:1], faces))
    pairs = cell_linked_pairs(torch.cat((particles,wall)),2*case.h())
    loads, support = add_exposed_tip_pressure(case, torch.zeros_like(faces), particles, pressures,
                                     wall, 1, pairs, torch.zeros_like(particles), torch.zeros_like(wall))
    if not torch.all(support > 1.e-30):
        raise ArithmeticError("manufactured tip stencil has no exterior support")
    actual = loads.reshape(2,-1,2)[:, -1].numpy()
    if torch.count_nonzero(loads.reshape(2,-1,2)[:, :-1]):
        raise ArithmeticError("tip pressure changed a side-interior station")
    # Independently integrate the virtual work of each linear endpoint shape function.
    x0,x1 = upper.numpy(), lower.numpy()
    e = x1-x0
    normal_length = np.array([-e[1],e[0]])
    expected = np.zeros((2,2))
    for knot, weight in zip(*np.polynomial.legendre.leggauss(3)):
        t = (1+knot)/2
        x = (1-t)*x0+t*x1
        traction = -(10.+5*x[0]-3*x[1])*normal_length * (weight/2)
        expected += np.outer([1-t,t],traction)
    error = np.linalg.norm(actual-expected)
    np.testing.assert_allclose(actual,expected,rtol=1.e-12,atol=1.e-13)
    # Close the outline at the fixed root for a divergence-theorem check.
    # The virtual root reaction participates only in this manufactured balance.
    side_pressures = 10. + 5*faces[:,0] - 3*faces[:,1]
    nodal = (integrate_beam_face_pressure(faces,side_pressures) + loads).numpy()
    upper_row, lower_row = faces.numpy().reshape(2,-1,2)
    polygon = np.concatenate((upper_row,lower_row[::-1]))
    following = np.roll(polygon,-1,axis=0)
    cross = polygon[:,0]*following[:,1] - polygon[:,1]*following[:,0]
    area = abs(cross.sum())/2
    centroid = ((polygon+following)*cross[:,None]).sum(axis=0)/(3*cross.sum())
    gradient = np.array([5.,-3.])
    exact_force = -area*gradient
    exact_moment = centroid[0]*exact_force[1]-centroid[1]*exact_force[0]
    root_edge = upper_row[0]-lower_row[0]
    root_normal_length = np.array([-root_edge[1],root_edge[0]])
    total_force = nodal.sum(axis=0)
    total_moment = np.sum(faces.numpy()[:,0]*nodal[:,1]-faces.numpy()[:,1]*nodal[:,0])
    for knot, weight in zip(*np.polynomial.legendre.leggauss(3)):
        x = lower_row[0] + (1+knot)*root_edge/2
        df = -(10.+x@gradient)*root_normal_length*weight/2
        total_force += df
        total_moment += x[0]*df[1]-x[1]*df[0]
    np.testing.assert_allclose(total_force,exact_force,rtol=1.e-12,atol=1.e-13)
    np.testing.assert_allclose(total_moment,exact_moment,rtol=1.e-12,atol=1.e-13)
    return dict(endpoint_forces_N_m=actual.tolist(), gaussian_resultant_N_m=expected.sum(axis=0).tolist(),
                nodal_error_N_m=float(error), length_m=float(length),
                polygon_area_m2=float(area), closed_force_error_N_m=float(np.linalg.norm(total_force-exact_force)),
                closed_moment_error_N=float(abs(total_moment-exact_moment)))


def run(archive):
    case = FSI2Case(dx=.02, affine_beam_pressure=True)
    rows = {"straight":measure(case,beam_initial_nodes(case,torch.device("cpu")))}
    for name in ("fluid-side-mean","fluid-side-mean-trapezoid"):
        with np.load(archive/(name+"-dx002-35s-state.npz"),allow_pickle=False) as state:
            rows[name+"-35s"] = measure(case,torch.from_numpy(state["beam_nodes"]))
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    rows=run(args.archive)
    if args.check_against:
        expected=json.loads(args.check_against.read_bytes())
        if expected.keys()!=rows.keys():
            raise ValueError("expected the same checkpoint geometries")
        for name,row in rows.items():
            for key,value in row.items():
                np.testing.assert_allclose(value,expected[name][key],rtol=1.e-12,atol=1.e-13)
    print(json.dumps(rows,indent=2,allow_nan=False))
