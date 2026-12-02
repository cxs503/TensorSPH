"""Measure the acceleration defect at rest before the cosine inlet ramp begins."""
import argparse
import json

import torch

from run_similarity_corrected import build_case
from tensorsph import droplet_impact as di
from tensorsph.fsi2_strong_coupling import _fluid_load
from tensorsph.fsi2_turek_hron import beam_boundary_geometry, initial_state


def measure(dx):
    case = build_case(dx, .2, 5., 10., 1400., 10.)
    state = initial_state(case)
    pos = state.fluid_pos
    if case.gravity or state.fluid_vel.count_nonzero() or state.beam_vel.count_nonzero():
        raise ValueError("the equilibrium reference requires zero gravity and velocities")
    load = _fluid_load(state, case, case.dt(), state.beam_nodes, state.beam_vel,
                       pos, state.fluid_vel, state.fluid_mass, case.fluid_config())
    magnitude = torch.linalg.vector_norm(load["acc"], dim=1)
    face = beam_boundary_geometry(state.beam_nodes, case)[0]
    cylinder_centre = pos.new_tensor([case.cylinder_x, case.cylinder_y])
    distances = torch.stack((
        torch.cdist(pos, face).amin(dim=1),
        (torch.linalg.vector_norm(pos-cylinder_centre, dim=1) - case.cylinder_d/2).abs(),
        torch.minimum(pos[:, 1], (case.channel_height-pos[:, 1]).abs()),
        pos[:, 0].abs(), (case.channel_length-pos[:, 0]).abs(),
    ))
    distance, region = distances.min(dim=0)
    # Pressure uses the neighbours' summation densities, reaching two kernel supports.
    region[distance > 4 * case.h()] = 5
    regions = {}
    for i, name in enumerate(("beam", "cylinder", "channel_wall", "inlet", "outlet", "interior")):
        mask = region == i
        if mask.any():
            values = magnitude[mask]
            regions[name] = dict(particles=len(values), peak_m_s2=float(values.max()),
                                 rms_m_s2=float(values.square().mean().sqrt()))
    # Rebuild the undeformed full particle lattice independently. In this
    # frozen control each missing site supplies one wall quadrature weight.
    xs = torch.arange(0, case.channel_length, dx, dtype=pos.dtype, device=pos.device) + dx/2
    ys = torch.arange(0, case.channel_height, dx, dtype=pos.dtype, device=pos.device) + dx/2
    full = torch.cartesian_prod(xs, ys)
    occupied = torch.zeros((len(xs), len(ys)), dtype=torch.bool, device=pos.device)
    ix, iy = torch.round(pos/dx-.5).long().T
    occupied[ix, iy] = True
    missing = full[~occupied.ravel()]
    in_cylinder = (missing-cylinder_centre).square().sum(dim=1) <= (case.cylinder_d/2+dx/2)**2
    controls = {}
    for name, cylinder, beam in (("surface_rows", state.cylinder_particles, face),
                                 ("lattice_cylinder", missing[in_cylinder], face),
                                 ("lattice_beam", state.cylinder_particles, missing[~in_cylinder]),
                                 ("lattice_both", missing[in_cylinder], missing[~in_cylinder])):
        wall = torch.cat((state.wall_static, cylinder, beam))
        _, _, acceleration = di.rhs(pos, state.fluid_vel, state.fluid_mass, case.fluid_config(),
                                    wall=wall, dt=case.dt())
        if name == "surface_rows":
            torch.testing.assert_close(acceleration, load["acc"])
        norm = torch.linalg.vector_norm(acceleration, dim=1)
        controls[name] = dict(cylinder_sites=len(cylinder), beam_sites=len(beam),
                              peak_m_s2=float(norm.max()), rms_m_s2=float(norm.square().mean().sqrt()))
    case.lattice_cylinder_support = True
    live = initial_state(case)
    supported = _fluid_load(live, case, case.dt(), live.beam_nodes, live.beam_vel, live.fluid_pos,
                            live.fluid_vel, live.fluid_mass, case.fluid_config())
    actual = torch.linalg.vector_norm(supported["acc"], dim=1)
    production = dict(peak_m_s2=float(actual.max()), rms_m_s2=float(actual.square().mean().sqrt()))
    peak = int(magnitude.argmax())
    return dict(dx_m=dx, dt_s=case.dt(), expected_acceleration_m_s2=0.,
                particles=len(pos), peak_position_m=pos[peak].tolist(),
                peak_m_s2=float(magnitude[peak]), rms_m_s2=float(magnitude.square().mean().sqrt()),
                regions=regions, frozen_wall_quadrature=controls, lattice_cylinder_solver=production)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx", type=float, nargs="+", default=[.02, .01])
    args = parser.parse_args()
    print(json.dumps([measure(dx) for dx in args.dx], indent=2, allow_nan=False))
