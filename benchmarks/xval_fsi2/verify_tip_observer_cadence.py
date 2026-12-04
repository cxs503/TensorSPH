"""Measure sensitivity of archived FSI2 tip amplitudes and periods to observer cadence."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tensorsph.fsi2_reference import LENGTH_SCALE, load_tip_series, upcrossing_times


def response(t, y):
    # Use a time integral so the mean is unchanged by inserting points on
    # linear segments. The end segments of the clipped native clock are shorter.
    dt=np.diff(t)
    mean=np.dot(dt,.5*(y[1:]+y[:-1]))/(t[-1]-t[0])
    crossings=upcrossing_times(t,y,mean)
    period=float(np.diff(crossings).mean()) if len(crossings)>=2 else None
    # Compare the crossing estimate with a Hann-windowed spectrum. The two
    # clipped native endpoints can be partial steps, so use a uniform FFT clock.
    regular=np.linspace(t[0],t[-1],len(t))
    signal=np.interp(regular,t,y)
    signal-=signal.mean()
    spectrum=np.abs(np.fft.rfft(signal*np.hanning(len(t))))
    spacing=1/(len(t)*(regular[1]-regular[0]))
    peak=float(spacing*(1+np.argmax(spectrum[1:]))) if np.ptp(y)>0 else None
    return dict(fft_peak_Hz=peak,fft_bin_width_Hz=float(spacing),half_range_mm=float(500*np.ptp(y)),mean_mm=float(1000*mean),
                upcrossings=len(crossings),period_s=period,
                frequency_Hz=1/period if period is not None else None)


def compare_cadence(t, y, observer, *, start, stop, phase=0.):
    t,y=np.asarray(t,dtype=float),np.asarray(y,dtype=float)
    if (t.ndim!=1 or t.shape!=y.shape or t.size<2 or not np.isfinite(t).all()
            or not np.isfinite(y).all() or not np.all(np.diff(t)>0)):
        raise ValueError("expected finite tip displacements on a strictly increasing clock")
    if not (math.isfinite(observer) and observer>0 and 0<=phase<observer and
            t[0]<=start<stop and math.isfinite(stop)):
        raise ValueError("invalid physical interval, observer cadence or phase")
    times=np.arange(start+phase,stop,observer)
    if len(times)<3 or times[-1]>t[-1]:
        raise ValueError("need at least three covered observer times")
    native=np.r_[times[0],t[(t>times[0])&(t<times[-1])],times[-1]]
    return dict(phase_s=phase,interval_s=times[[0,-1]].tolist(),
                native_samples=len(native),observer_samples=len(times),
                native=response(native,np.interp(native,t,y)),
                observer=response(times,np.interp(times,t,y)))


def measure(root):
    # One upstream output is one D/U, with D=0.1 m and matched U=0.2 m/s.
    cadence=.1/.2
    simulations=[]
    for name in ("reflected-half-clamp-dx001-45s.npz","reflected-half-clamp-dx002-45s.npz",
                 "fluid-side-quadrature-45s/similarity_corrected_fluid-side-mean-trapezoid-dx002.npz"):
        path=root/"docs/xval_fsi2/assets"/name
        with np.load(path,allow_pickle=False) as h:
            phases=[compare_cadence(h["t"],h["tip_y"],cadence,start=35.,stop=45.,phase=offset)
                    for offset in (0.,.125,.25,.375)]
        simulations.append(dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),phases=phases))
    references=[]
    ref_dir=root/"benchmarks/xval_fsi2/reference/oss"
    for run in ("0","4","9"):
        n,position=load_tip_series(run,ref_dir)
        result=response(np.arange(n)*cadence,position[:,1]/LENGTH_SCALE)
        result["mean_tip_position_y_mm"]=result.pop("mean_mm")
        path=ref_dir/f"BeamObserver_Position_Run_{run}_result.xml"
        references.append(dict(run=run,samples=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**result))
    return dict(observer_cadence_s=cadence,nyquist_Hz=.5/cadence,reference_outputs=references,
                simulations=simulations)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(measure(p.parse_args().root),indent=2,allow_nan=False))
