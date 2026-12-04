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
