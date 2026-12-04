from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/xval_fsi2"))
from compare_quadrature_lift_extrema import partition


def test_opposing_load_and_asynchronous_component_extremum():
    time = np.arange(3.)
    beam = np.array([0., 12., 10.])
    pressure = beam + np.array([0., -9., -2.])
    result = partition(time, beam, pressure, np.array([0., 0., 2.]), 2.)
    assert result == dict(minimum_s=0., maximum_s=2., amplitude_cl=2.5,
                          beam_pressure_cl=2.5, cylinder_pressure_cl=-.5, viscous_cl=.5)
