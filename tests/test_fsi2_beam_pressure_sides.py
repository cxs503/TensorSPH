from pathlib import Path
import sys

import pytest
import torch
from tensorsph.fsi2_turek_hron import boundary_pressure_from_fluid, boundary_pressure_from_fluid_linear_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/xval_fsi2"))
from verify_affine_beam_pressure import measure
from verify_beam_pressure_sides import strip


@pytest.mark.parametrize("angle", [0., 37., 90.])
def test_opposite_fluid_pressures_stay_separate_on_rotated_beam(angle):
    full, sided = strip(.02, angle)
    assert full["relative_force_error"] > 0.01
    assert sided["peak_pressure_error_pa"] < 1e-12
    assert sided["relative_force_error"] < 1e-12


def test_station_with_only_backside_neighbours_reports_no_support():
    x = torch.tensor([[0.,-.01]],dtype=torch.float64)
    args = (x, torch.tensor([3.]), torch.zeros_like(x), 0, torch.tensor([[0,1]]), .02)
    n = torch.tensor([[0.,1.]],dtype=torch.float64)
    pressure, support = boundary_pressure_from_fluid(*args, normals=n, fluid_side_only=True)
    assert pressure.item() == support.item() == 0.
    with pytest.raises(ValueError, match="outward normal"):
        boundary_pressure_from_fluid(*args, fluid_side_only=True)

@pytest.mark.parametrize("angle", [0., 37., 90.])
def test_sided_affine_strip_recovers_force_and_discrete_moment(angle):
    sided_mean, pooled_fit, sided_fit = measure(.02, angle)
    assert sided_mean["force_relative_error"] > .01
    assert pooled_fit["force_relative_error"] > .1
    assert sided_fit["peak_wall_pressure_error_pa"] < 1.e-12
    assert sided_fit["force_relative_error"] < 1.e-12
    assert sided_fit["clamp_moment_nm_per_m"] == pytest.approx(
        sided_fit["trapezoidal_moment_nm_per_m"], abs=1.e-12, rel=0.)
    assert abs(sided_fit["clamp_moment_nm_per_m"] - sided_fit["exact_moment_nm_per_m"]) > 1.e-5


def test_sided_affine_rank_deficient_support_uses_only_front_pressure():
    pos = torch.tensor([[0., .01], [0., -.01]], dtype=torch.float64)
    wall = torch.zeros((2, 2), dtype=pos.dtype)
    pressures = torch.tensor([3., 9.], dtype=pos.dtype)
    pairs = torch.tensor([[0, 3], [1, 3]])
    normals = torch.tensor([[0., 1.]], dtype=pos.dtype)
    p, support = boundary_pressure_from_fluid_linear_exact(
        pos, pressures, wall, 1, 2, pairs, .02, outward_normals=normals)
    assert p.item() == 3. and support.item() > 0.
    p, support = boundary_pressure_from_fluid_linear_exact(
        pos, pressures, wall, 1, 2, pairs[1:], .02, outward_normals=normals)
    assert p.item() == 0. and support.item() == 0.


@pytest.mark.parametrize("impedance", [False, True])
def test_affine_beam_pressure_at_moving_wall_with_rank_two_support(impedance):
    pos = torch.tensor([[0., .01], [.01, .02], [-.01, .02], [0., -.01]], dtype=torch.float64)
    wall = torch.zeros((2, 2), dtype=pos.dtype)
    pairs = torch.tensor([[0, 5], [1, 5], [2, 5], [3, 5]])
    normals = torch.tensor([[0., 1.]], dtype=pos.dtype)
    pressures = 3. + 4.*pos[:,0] + 6.*pos[:,1]
    pressures[-1] = -200.
    options = {}
    if impedance:
        velocities = torch.zeros_like(pos)
        velocities[:,1] = 1. + 2.*pos[:,1]
        wall_velocities = torch.zeros_like(wall)
        wall_velocities[1,1] = 1.5
        options = dict(vel=velocities, wall_vel=wall_velocities, rho0=2., sound_speed=3.)
    p, support = boundary_pressure_from_fluid(
        pos, pressures, wall, 1, pairs, .025, normals=normals,
        fluid_side_only=True, affine_fit=True, **options)
    assert support.item() > 0.
    assert p.item() == pytest.approx(6. if impedance else 3., abs=1.e-12, rel=0.)


@pytest.mark.parametrize("limit", [1., 2., 4., None])
def test_pressure_amplification_limit_bounds_worst_case_input(limit):
    # Closely spaced rows are far from the wall relative to their separation.
    # Exact affine extrapolation from pressures at y=1 and 1.1 uses weights
    # 11 and -10 respectively, with an unconstrained one-norm of 21.
    pos = torch.tensor([[-.1, 1.], [.1, 1.], [-.1, 1.1], [.1, 1.1]], dtype=torch.float64)
    wall = torch.zeros((1, 2), dtype=pos.dtype)
    normal = torch.tensor([[0., 1.]], dtype=pos.dtype)
    pairs = torch.tensor([[i,len(pos)] for i in range(len(pos))])
    def sample(p):
        return boundary_pressure_from_fluid(
            pos,p,wall,0,pairs,1.,normals=normal,fluid_side_only=True,
            affine_fit=True,amplification_limit=limit)[0].item()
    eye = torch.eye(len(pos),dtype=pos.dtype)
    coefficients = torch.tensor([sample(p) for p in eye], dtype=pos.dtype)
    gain = coefficients.abs().sum().item()
    assert coefficients.sum().item() == pytest.approx(1., abs=1.e-12)
    assert sample(coefficients.sign()) == pytest.approx(gain, abs=1.e-12)
    if limit is None:
        assert gain == pytest.approx(21., abs=1.e-11)
        assert sample(pos[:,1]) == pytest.approx(0., abs=1.e-12)
    else:
        assert gain <= limit + 1.e-12
        assert sample(torch.ones(len(pos),dtype=pos.dtype)) == pytest.approx(1.)
