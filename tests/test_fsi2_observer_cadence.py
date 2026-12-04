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


@pytest.mark.parametrize("n",[1000,1001])
def test_frequency_band_power_and_reconstruction_for_two_exact_modes(n):
    from benchmarks.xval_fsi2.verify_tip_frequency_bands import split_energy

    t=np.arange(n)*10/n
    y=.003*np.sin(2*np.pi*.4*t)+.004*np.cos(2*np.pi*1.5*t)
    result=split_energy(t,y,1.,(.26,.6))
    assert result["band_shares"]["in_viv"]==pytest.approx(9/25)
    assert result["band_shares"]["above_nyquist"]==pytest.approx(16/25)
    assert result["native_variance_m2"]==pytest.approx(.5*(.003**2+.004**2))
    assert result["below_nyquist"]["half_range_mm"]==pytest.approx(3.,abs=.001)
    assert result["reconstruction_error_m"]<1e-16
