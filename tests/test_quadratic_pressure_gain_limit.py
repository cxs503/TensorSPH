import pytest
import torch

from tensorsph.fsi2_turek_hron import boundary_pressure_from_fluid_quadratic_exact


@pytest.mark.parametrize("count", [3, 8])
@pytest.mark.parametrize("cap", [1.0, 1.5, 2.0])
def test_pressure_weights_are_bounded_and_preserve_constants(count, cap):
    pos = torch.tensor(
        [
            [0.4, -0.5],
            [0.4, 0.4],
            [0.9, 0.0],
            [0.2, 0.7],
            [0.65, 0.1],
            [0.8, -0.3],
            [0.1, -0.2],
            [0.75, -0.8],
        ],
        dtype=torch.float64,
    )[:count]
    wall = torch.zeros((1, 2), dtype=pos.dtype)
    pairs = torch.stack((torch.arange(count), torch.full((count,), count)), dim=1)

    def intercept(pressure):
        return boundary_pressure_from_fluid_quadratic_exact(
            pos,
            pressure,
            wall,
            0,
            1,
            pairs,
            1.0,
            affine_fallback=True,
            amplification_limit=cap,
        )[0][0]

    weights = torch.stack([intercept(v) for v in torch.eye(count, dtype=pos.dtype)])
    assert float(weights.abs().sum()) <= cap + 1e-10
    assert float(intercept(torch.ones_like(weights))) == pytest.approx(1.0)
    assert float(intercept(weights.sign())) == pytest.approx(float(weights.abs().sum()))


@pytest.mark.parametrize("cap", [0.0, float("nan"), float("inf")])
def test_invalid_gain_limit(cap):
    with pytest.raises(ValueError, match="amplification_limit"):
        boundary_pressure_from_fluid_quadratic_exact(
            None, None, None, 0, 0, None, 1.0, amplification_limit=cap
        )
