"""Integrate a manufactured affine pressure on straight, curved and archived beam faces."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorsph.fsi2_turek_hron import (FSI2Case, beam_initial_nodes, beam_boundary_geometry,
    boundary_force_from_pressure, integrate_beam_face_pressure)


def measure(nodes, case, label):
    points, normals, _, lengths = beam_boundary_geometry(nodes, case)
    faces = points.numpy().reshape(2, -1, 2)
    def pressure(x, side):
        return 10. + 5*x[..., 0] - 3*x[..., 1] + (2. if side == 0 else -2.)
    values = torch.from_numpy(np.concatenate([pressure(face, side) for side,face in enumerate(faces)]))
    forces = integrate_beam_face_pressure(points,values)
    old = boundary_force_from_pressure(values,normals,lengths)
    # Arbitrary virtual velocity, linearly interpolated between its station values.
    virtual = np.stack([np.sin(8*faces[...,0]),np.cos(11*faces[...,1])], axis=-1)
    force = np.zeros(2)
    moment = work = 0.
    knots, weights = np.polynomial.legendre.leggauss(3)
    for side,face in enumerate(faces):
        delta = np.diff(face,axis=0)
        oriented = (1 if side == 0 else -1)*np.stack([delta[:,1],-delta[:,0]],axis=1)
        for knot, weight in zip((knots+1)/2, weights/2):
            x = face[:-1]+knot*delta
            df = weight*pressure(x, side)[:,None]*oriented
            velocity = (1-knot)*virtual[side,:-1]+knot*virtual[side,1:]
            force += df.sum(axis=0)
            moment += (x[:,0]*df[:,1]-x[:,1]*df[:,0]).sum()
            work += (df*velocity).sum()
    result = {}
    for name, samples in [('reference_span',old),('current_segments',forces)]:
        f = samples.numpy()
        x = points.numpy()
        result[name] = dict(resultant_error_N_m=float(np.linalg.norm(f.sum(axis=0)-force)),
                            moment_error_N=float(abs((x[:,0]*f[:,1]-x[:,1]*f[:,0]).sum()-moment)),
                            power_error_W_m=float(abs((f*virtual.reshape(-1,2)).sum()-work)))
    if max(result['current_segments'].values()) > 1e-12:
        raise ArithmeticError("segment pressure integration failed the independent force, moment or virtual power test")
    return dict(geometry=label, station_count=len(faces[0]),exact_resultant_N_m=force.tolist(),
                exact_moment_N=float(moment),exact_power_W_m=float(work),errors=result)


def run(archive):
    case=FSI2Case(dx=.02, trapezoidal_beam_traction=True)
    nodes=beam_initial_nodes(case,torch.device("cpu"))
    straight=measure(nodes,case,"straight")
    curved=nodes.clone()
    s=(nodes[:,0]-nodes[0,0])/case.beam_length
    curved[:,0] += .04*s.square()
    curved[:,1] += .06*s.square()
    rows=[straight,measure(curved,case,"stretched_curved")]
    for name in ("fluid-side-mean","fluid-side-mean-trapezoid"):
        with np.load(archive/(name+"-dx002-35s-state.npz"),allow_pickle=False) as state:
            rows.append(measure(torch.from_numpy(state["beam_nodes"]),case,name+"-35s"))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.archive),indent=2,allow_nan=False))
