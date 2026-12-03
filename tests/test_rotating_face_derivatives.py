import pytest
import torch

from tensorsph.fsi2_turek_hron import (
    FSI2Case,
    _beam_structural_load,
    beam_boundary_geometry,
    beam_face_velocity,
)


@pytest.mark.parametrize("short", [False, True])
def test_rotating_faces_agree_with_geometry_derivatives_and_inference(short):
    case = FSI2Case(dx=0.02, rotating_beam_faces=True)
    nodes = torch.tensor(
        [[0.0, 0.0], [0.08, 0.06], [0.14, 0.05], [0.21, 0.03]], dtype=torch.float64
    )
    if short:
        nodes[1] = nodes[0] + 1e-14
    velocity = torch.tensor(
        [[0.0, 0.04], [0.05, 0.085], [0.02, 0.09], [0.01, 0.1]], dtype=nodes.dtype
    )
    pos, _, interp, _ = beam_boundary_geometry(nodes, case)
    force = torch.linspace(-1.0, 2.0, pos.numel(), dtype=nodes.dtype).reshape_as(pos)

    def geometry(q):
        return beam_boundary_geometry(q, case)[0]

    _, reference_velocity = torch.func.jvp(geometry, (nodes,), (velocity,))
    _, transpose = torch.func.vjp(geometry, nodes)
    (reference_force,) = transpose(force)
    with torch.inference_mode():
        actual_velocity = beam_face_velocity(case, nodes, velocity, interp)
        actual_force = _beam_structural_load(case, None, nodes, interp, force)
    torch.testing.assert_close(actual_velocity, reference_velocity, atol=1e-14, rtol=3e-13)
    torch.testing.assert_close(
        actual_force, reference_force * case.load_scale, atol=1e-14, rtol=3e-13
    )
