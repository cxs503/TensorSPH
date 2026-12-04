import pytest
import torch

from tensorsph.fsi2_turek_hron import integrate_beam_face_pressure


def test_consistent_face_loads_reproduce_linear_pressure_and_moment():
    points = torch.tensor([[0., .1], [1., .1], [0., -.1], [1., -.1]],dtype=torch.float64)
    pressure = torch.tensor([0., 3., 2., 2.],dtype=points.dtype)
    actual = integrate_beam_face_pressure(points,pressure)
    expected = points.new_tensor([[0., -.5], [0., -1.], [0., 1.], [0., 1.]])
    torch.testing.assert_close(actual,expected)
    # Rotating a panel rotates each load; rigid translations leave it unchanged.
    rotation = points.new_tensor([[0., 1.], [-1., 0.]])
    rotated = integrate_beam_face_pressure(points @ rotation + 7.,pressure)
    torch.testing.assert_close(rotated,expected @ rotation)
    with pytest.raises(ValueError):
        integrate_beam_face_pressure(points[:3], pressure)


def test_exposed_end_force_is_inward_and_uses_exterior_particles():
    from tensorsph.fsi2_turek_hron import FSI2Case, add_exposed_tip_pressure
    from tensorsph.neighbor_search import cell_linked_pairs

    case = FSI2Case(dx=.02)
    wall = torch.tensor([[0., .01], [.35, .01], [0., -.01], [.35, -.01]], dtype=torch.float64)
    pos = wall.new_tensor([[.36,0.], [.34,0.]])
    pressures = wall.new_tensor([4., 1004.])
    pairs = cell_linked_pairs(torch.cat((pos,wall)), 2*case.h())
    def load(p, neighbours):
        return add_exposed_tip_pressure(case, torch.zeros_like(wall), pos, p, wall,
                                        0, neighbours, torch.zeros_like(pos), torch.zeros_like(wall))
    expected = torch.zeros_like(wall)
    expected[[1,3],0] = -.04
    loads, support = load(pressures,pairs)
    torch.testing.assert_close(loads, expected)
    assert torch.all(support > 0.)
    empty, support = load(pressures,pairs[:0])
    torch.testing.assert_close(empty, torch.zeros_like(wall))
    assert torch.count_nonzero(support) == 0
    case.use_beam_pair_load = True
    with pytest.raises(ValueError,match="pressure-derived"):
        load(pressures,pairs)
