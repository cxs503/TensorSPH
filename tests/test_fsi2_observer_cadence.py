import numpy as np
import pytest

from benchmarks.xval_fsi2.verify_tip_observer_cadence import compare_cadence


@pytest.mark.parametrize("frequency,observed",[(.5,.5),(1.5,.5)])
def test_below_nyquist_and_aliased_tones(frequency,observed):
    t=np.arange(0.,21.,.01)
    x=.003*np.sin(2*np.pi*frequency*t+.2)
    r=compare_cadence(t,x,.5,start=0.,stop=20.5)
    assert r["native"]["frequency_Hz"]==pytest.approx(frequency,abs=1e-5)
    assert r["observer"]["frequency_Hz"]==pytest.approx(observed,abs=1e-12)
    for key,f in (("native",frequency),("observer",observed)):
        assert abs(r[key]["fft_peak_Hz"]-f) <= r[key]["fft_bin_width_Hz"]
    assert r["observer"]["half_range_mm"]<=r["native"]["half_range_mm"]+1e-12


def test_no_period_from_constant_tip_and_no_extrapolation():
    t=np.arange(21.)
    assert compare_cadence(t,t*0,1.,start=1.,stop=12.)["observer"]["period_s"] is None
    with pytest.raises(ValueError,match="covered"):
        compare_cadence(t,t,.5,start=19.,stop=22.)
