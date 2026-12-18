"""Rigid rotation and a unit resultant tangential force on each offset beam face."""
import json

import torch

from run_similarity_corrected import build_case
from tensorsph.fsi2_turek_hron import (
    _beam_structural_load, beam_boundary_geometry, beam_face_velocity, initial_state,
)


def measure(thickness, angle):
    case = build_case(.02, .2, 5., 10.)
    case.beam_thickness = thickness
    nodes = initial_state(case).beam_nodes
    theta = nodes.new_tensor(angle)
    rotation = torch.stack((torch.stack((theta.cos(), -theta.sin())),
                            torch.stack((theta.sin(), theta.cos()))))
    nodes = nodes @ rotation.T
    pos, _, interp, _ = beam_boundary_geometry(nodes, case)
    omega = 2.
    velocity = omega * torch.stack((-nodes[:, 1], nodes[:, 0]), dim=1)
    half = len(pos) // 2
    force = torch.zeros_like(pos)
    force[:half] = rotation[:, 0] / half
    force[half:] = -force[:half]
    rows = []
    for enabled in (False, True):
        case.rotating_beam_faces = enabled
        nodal = _beam_structural_load(case, None, nodes, interp, force)
        boundary_vel = beam_face_velocity(case, nodes, velocity, interp)
        rows.append(dict(rotating=enabled, resultant_N_m=nodal.sum(0).tolist(),
                         moment_N=float((nodes[:, 0]*nodal[:, 1] - nodes[:, 1]*nodal[:, 0]).sum()),
                         face_power_W_m=float((force * boundary_vel).sum()),
                         nodal_power_W_m=float((nodal * velocity).sum())))
    return dict(thickness_m=thickness, angle_rad=angle, face_resultant_N_m=1.,
                angular_velocity_rad_s=omega, reference_moment_N=-thickness,
                reference_power_W_m=-thickness*omega, measurements=rows)


if __name__ == "__main__":
    print(json.dumps([measure(thickness, angle) for angle in (0., .7)
                      for thickness in (.01, .02, .04)], indent=2, allow_nan=False))
