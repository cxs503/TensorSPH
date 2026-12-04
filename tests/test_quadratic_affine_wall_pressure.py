import pytest
import torch
from tensorsph.fsi2_turek_hron import boundary_pressure_from_fluid_quadratic_exact


@pytest.mark.parametrize("height", [0.0, 0.5])
def test_three_noncollinear_neighbours_recover_affine_intercept(height):
    pos = torch.tensor(
        [[0.4, -0.5], [0.4, 0.4], [0.4 + height, 0.0]], dtype=torch.float64
    )
    wall = torch.zeros((1, 2), dtype=pos.dtype)
    pressure = 4.0 + 3 * pos[:, 0] + 2 * pos[:, 1]
    pairs = torch.tensor([[0, 3], [1, 3], [2, 3]])

    def value(affine):
        return boundary_pressure_from_fluid_quadratic_exact(
            pos, pressure, wall, 0, 1, pairs, 1.0, affine_fallback=affine
        )[0].item()

    if height:
        assert value(True) == pytest.approx(4.0, abs=1e-12)
        assert value(False) > 5.0
    else:
        assert value(True) == pytest.approx(value(False), abs=1e-12)


def test_resolved_quadratic_station_with_affine_neighbour():
    offsets = torch.tensor(
        [
            [0.4, -0.5],
            [0.4, 0.4],
            [0.9, 0.0],
            [0.2, 0.7],
            [0.65, 0.1],
            [0.8, -0.3],
            [0.1, -0.2],
        ],
        dtype=torch.float64,
    )
    wall = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=offsets.dtype)
    pos = torch.cat((offsets, offsets[:3] + wall[1]))
    x, y = offsets.T
    pressure = torch.cat((4 + x + 2 * y + 3 * x * x - x * y, 7 + x[:3] - y[:3]))
    indices = torch.arange(len(pos))
    pairs = torch.stack((indices, len(pos) + (indices >= len(offsets)).long()), dim=1)
    actual, _ = boundary_pressure_from_fluid_quadratic_exact(
        pos, pressure, wall, 0, 2, pairs, 1.0, affine_fallback=True
    )
    torch.testing.assert_close(
        actual, torch.tensor([4.0, 7.0], dtype=pos.dtype), atol=1e-11, rtol=0.0
    )
