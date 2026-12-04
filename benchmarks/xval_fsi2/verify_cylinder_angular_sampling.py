"""Refine only the cylinder pressure quadrature on one archived FSI2 fluid state."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorsph.fsi2_strong_coupling import _fluid_load
from tensorsph.fsi2_turek_hron import (boundary_force_from_pressure, boundary_pressure_from_fluid,
                                      boundary_pressure_from_fluid_linear_exact, cylinder_surface_geometry)
from tensorsph.neighbor_search import cell_linked_pairs
from verify_fsi2_tip_developed_window import developed_state


def drag_variance(history):
    """Share of the continuous-time variance using linear force segments."""
    t = history["t"]
    components = dict(cylinder_pressure=history["body_drag_fit"]-history["drag"],
                      beam_pressure=history["drag"], beam_viscous=history["beam_drag_friction"],
                      cylinder_viscous=history["drag_viscous"]-history["beam_drag_friction"])
    total = history["body_drag_fit"]+history["drag_viscous"]
    dt = np.diff(t)
    if len(dt)==0 or not np.all(dt>0) or not all(np.isfinite(v).all() for v in components.values()):
        raise ValueError("expected finite force histories with increasing times")
    np.testing.assert_allclose(sum(components.values()), total, atol=1e-12, rtol=1e-13)
    w = dt / (t[-1]-t[0])
    def centred(values):
        return values - np.dot(w,(values[:-1]+values[1:])/2)
    def product(a,b):
        # Integral of two linear interpolants divided by elapsed time.
        return float(np.dot(w,(2*a[:-1]*b[:-1]+a[:-1]*b[1:]+a[1:]*b[:-1]+2*a[1:]*b[1:])/6))
    y = centred(total)
    variance = product(y,y)
    if variance <= 0.:
        raise ValueError("expected nonconstant total drag")
    shares = {k:product(centred(v),y)/variance for k,v in components.items()}
    if abs(sum(shares.values())-1.)>1e-12:
        raise ArithmeticError("drag covariance shares do not recover total variance")
    return dict(interval_s=[float(t[0]),float(t[-1])],samples=len(t),variance_N2_per_m2=variance,shares=shares)


def measure(archive):
    case,state = developed_state(archive,False)
    case.wall_impedance = False  # The developed strong-coupling trajectory disables the Robin pressure term.
    cfg = case.fluid_config()
    dt = case.dt()
    cfg.dt = dt
    state_load = _fluid_load(state,case,dt,state.beam_nodes,state.beam_vel,state.fluid_pos,
                             state.fluid_vel,state.fluid_mass,cfg,record_particle_pressure=True)
    pressure = state_load["particle_pressure"]
    pos = state.fluid_pos
    native = len(state.cylinder_particles)
    rows = []
    for multiple in (1,2,4,8,16):
        n = native*multiple
        ring,normals,arc = cylinder_surface_geometry(case,station_count=n)
        pairs = cell_linked_pairs(torch.cat((pos,ring)),2*case.h())
        observations = {}
        for label,fn,field in (("kernel_average",boundary_pressure_from_fluid,"f_cyl"),
                               ("linear_fit",boundary_pressure_from_fluid_linear_exact,"f_cyl_fit")):
            if label=="kernel_average":
                p,w = fn(pos,pressure,ring,0,pairs,case.h(),wall_stop_idx=n)
            else:
                p,w = fn(pos,pressure,ring,0,n,pairs,case.h())
            traction = boundary_force_from_pressure(p,normals,arc)
            if multiple==1:
                torch.testing.assert_close(traction,state_load[field],atol=1e-10,rtol=1e-11)
            if not (w>0).all():
                raise ArithmeticError("expected positive pressure support on every observation station")
            observations[label] = dict(force_N_per_m=traction.sum(0).tolist(),pressure_Pa=p.tolist())
        rows.append(dict(stations=n,**observations))
    with np.load(archive/"exposed-tip-developed-sides.npz", allow_pickle=False) as history:
        covariance = drag_variance(history)
    return dict(drag_variance=covariance,checkpoint_time_s=state.time,fluid_particles=len(pos),native_cylinder_particles=native,
                radius_m=case.cylinder_d/2,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    print(json.dumps(measure(parser.parse_args().archive),indent=2,allow_nan=False))
