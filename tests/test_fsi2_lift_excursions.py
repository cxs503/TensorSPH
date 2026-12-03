from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/xval_fsi2"))
from compare_lift_excursions import excursions


def test_total_extrema_are_synchronized_and_failed_step_is_visible():
    t = np.arange(4)
    data = excursions(t, [2,0,5,1], [1,2,6,0], [0,-4,3,1], [1,1,0,1], 2., (0., 1.))
    assert data["samples"] == 4 and data["outside_samples"] == 1
    assert data["unconverged_samples"] == 1 and data["converged_outside_samples"] == 0
    assert data["full_half_range_cl"] == 2.75
    assert data["converged_half_range_cl"] == .75
    assert data["extrema"]["max"] == dict(time_s=2., total_cl=4.5, beam_pressure_cl=2.5,
                                          cylinder_pressure_cl=.5, viscous_cl=1.5, coupling_converged=False)


def test_incomplete_convergence_history_is_refused():
    with pytest.raises(ValueError, match="aligned"):
        excursions(np.arange(3), [1,2,3], [1,2,3], [1,2,3], [1,0], 1., (0.,1.))
