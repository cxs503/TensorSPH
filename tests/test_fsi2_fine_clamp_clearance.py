import math
import sys
from pathlib import Path

import pytest
import torch

from tensorsph.fsi2_turek_hron import FSI2Case, beam_wall_clearances

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks/xval_fsi2"))
from compare_fine_clamp_clearance import check_controls


@pytest.mark.parametrize("angle", [-.2, 0., .2])
def test_straight_beam_face_distance_to_horizontal_walls(angle):
    case=FSI2Case(dx=.01)
    reach=torch.linspace(0.,case.beam_length,35,dtype=torch.float64)
    nodes=torch.stack((.25+reach*math.cos(angle), .2+reach*math.sin(angle)),dim=1)
    got=beam_wall_clearances(nodes,case)
    offset=.5*case.beam_thickness*math.cos(angle)
    assert got["beam_top_clearance_m"] == pytest.approx(case.channel_height-nodes[:,1].max().item()-offset)
    assert got["beam_bottom_clearance_m"] == pytest.approx(nodes[:,1].min().item()-offset)


def test_control_comparison_detects_an_unrelated_parameter_change():
    full=dict(dx=.01, reflected_outlet=True, max_iter=6)
    half=dict(full,half_cell_clamp=True,trapezoidal_beam_traction=False)
    assert check_controls(full,half)==full
    with pytest.raises(ValueError,match="must match"):
        check_controls(full,dict(half,max_iter=4))
