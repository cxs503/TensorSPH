from pathlib import Path
import sys

import pytest
import torch
from tensorsph.fsi2_turek_hron import boundary_pressure_from_fluid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/xval_fsi2"))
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
