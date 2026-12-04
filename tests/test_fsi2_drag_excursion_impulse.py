import pytest
from benchmarks.xval_fsi2.verify_drag_excursion_impulse import positive_impulse


def test_triangle_partial_intervals_and_zero_plateau():
    result=positive_impulse([0,1,3,4,5,6],[-1,1,-1,0,0,2])
    assert result["time_s"]==pytest.approx(2.5)
    assert result["excess_impulse_N_s_per_m"]==pytest.approx(1.75)
