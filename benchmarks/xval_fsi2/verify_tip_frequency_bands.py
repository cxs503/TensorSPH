"""Separate the measured tip signal at the Nyquist frequency of the external observer."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.xval_fsi2.verify_tip_observer_cadence import response
from tensorsph.fsi2_beam_modes import period_strouhal_band_s


def split_energy(clock, values, cutoff, viv_band):
    if not (0<viv_band[0]<viv_band[1]<cutoff):
        raise ValueError("expected a positive response band below the observer Nyquist frequency")
    n=len(clock)
    t=np.linspace(clock[0],clock[-1],n)
    y=np.interp(t,clock,values)
    y-=y.mean()
    f=np.fft.rfftfreq(n,t[1]-t[0])
    if len(f)<2 or f[-1]<=cutoff:
        raise ValueError("native Nyquist must exceed the observer cutoff")
    bands={"below_viv": f<viv_band[0], "in_viv": (f>=viv_band[0])&(f<=viv_band[1]),
           "above_viv_resolved": (f>viv_band[1])&(f<=cutoff), "above_nyquist": f>cutoff}
    spectrum=np.fft.rfft(y)
    # An unpaired Nyquist bin has unit weight in the one-sided Parseval sum.
    weights=np.full(len(f),2.)
    weights[0]=1.
    if n%2==0:
        weights[-1]=1.
    def power(fft,window_power):
        energy=weights*np.abs(fft)**2/(n*n*window_power)
        return {key:float(energy[mask].sum()) for key,mask in bands.items()}
    raw=power(spectrum,1.)
    window=np.hanning(n)
    tapered=power(np.fft.rfft(y*window),np.mean(window**2))
    var=float(np.mean(y*y))
    if not np.isclose(sum(raw.values()),var,rtol=1e-11,atol=1e-25):
        raise ArithmeticError("spectral bins do not recover native mean-square displacement")
    kept=np.fft.irfft(spectrum*(f<=cutoff),n=n)
    removed=np.fft.irfft(spectrum*(f>cutoff),n=n)
    error=float(np.max(abs(y-kept-removed)))
    if error>1e-12*max(1.,np.max(abs(y))):
        raise ArithmeticError("frequency components do not reconstruct the native signal")
    def shares(e):
        total=sum(e.values())
        return {key:(p/total if total else None) for key,p in e.items()}
    return dict(native_samples=n,bin_width_Hz=float(f[1]),native_variance_m2=var,
                band_shares=shares(raw),hann_band_shares=shares(tapered),
                reconstruction_error_m=error,native=response(t,y),below_nyquist=response(t,kept))


def measure(root):
    base=root/"docs/xval_fsi2/assets"
    source=json.loads((base/"tip-observer-cadence.json").read_text())
    cutoff=source["nyquist_Hz"]
    periods=period_strouhal_band_s(.2,.1)
    band=(1/periods[1],1/periods[0])
    rows=[]
    for record in source["simulations"]:
        with np.load(base/record["file"],allow_pickle=False) as archive:
            t,y=archive["t"],archive["tip_y"]
        lo,hi=record["phases"][0]["interval_s"]
        clock=np.r_[lo,t[(t>lo)&(t<hi)],hi]
        values=np.interp(clock,t,y)
        result=split_energy(clock,values,cutoff,band)
        rows.append(dict(file=record["file"],interval_s=[lo,hi],observer_cutoff_Hz=cutoff,
                         viv_band_Hz=band,**result))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(measure(p.parse_args().root),indent=2,allow_nan=False))
