"""Check rank, pressure offsets, length units and station isolation of quadratic wall fits."""
import argparse
import json

import torch

from tensorsph.fsi2_turek_hron import boundary_pressure_from_fluid_quadratic_exact


def evaluate(length_m, gauge, dtype):
    # Coordinates below are in units of h. Station 0 has 2-D support. Station 1
    # has six neighbours on a line parallel to its tangent; station 2 is empty.
    full = torch.tensor([[.25,-.8],[.25,-.3],[.25,.55],[.6,-.6],[.6,.15],
                         [.6,.8],[1.,-.4],[1.,.4],[1.25,0]],dtype=dtype)
    line = torch.tensor([[.7,y] for y in (-.8,-.5,-.2,.15,.45,.8)],dtype=dtype)
    wall = torch.tensor([[0.,0.],[5.,0.],[10.,0.]],dtype=dtype)/length_m
    coords = torch.cat((full,line))
    pos = torch.cat((full/length_m,line/length_m+wall[1]))
    x,y=coords.T
    pressure=gauge+3+4*x-2*y+1.5*x*x+.5*x*y-.75*y*y
    station=torch.tensor([0]*len(full)+[1]*len(line))
    pairs=torch.stack((torch.arange(len(pos)),len(pos)+station),dim=1)
    p,w=boundary_pressure_from_fluid_quadratic_exact(pos,pressure,wall,0,3,pairs,1/length_m)
    # Independent 2D cubic-kernel mean for the rank-deficient cloud.
    q=torch.linalg.vector_norm(line,dim=1)
    kernel=torch.where(q<1,1-1.5*q*q+.75*q**3,.25*(2-q)**3)
    fallback=float(torch.sum(kernel.double()*pressure[len(full):].double())/kernel.double().sum())
    return dict(length_unit_m=length_m,gauge_Pa=gauge,dtype=str(dtype),surface_pressure_Pa=p.tolist(),
                expected_Pa=[gauge+3,fallback,0.],error_Pa=[float(p[0])-gauge-3,float(p[1])-fallback,float(p[2])],
                supported=(w>0).tolist())


def measure():
    return [evaluate(unit,gauge,dtype) for dtype in (torch.float64,torch.float32)
            for unit in (1.,1000.,1.e13) for gauge in (0.,1024.)]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(measure(),indent=2,allow_nan=False))
