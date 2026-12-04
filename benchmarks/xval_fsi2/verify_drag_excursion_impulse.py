"""Integrate drag outside the published FSI2 mean-plus/minus-amplitude interval."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorsph.fsi2_reference import BENCHMARK_FORCES


def positive_impulse(t, residual):
    """Duration and integral above zero for linearly interpolated signed samples."""
    t, residual = np.asarray(t), np.asarray(residual)
    if (t.ndim != 1 or t.shape != residual.shape or len(t)<2 or not np.isfinite(t).all()
            or not np.isfinite(residual).all() or np.any(np.diff(t)<=0)):
        raise ValueError("expected finite signed samples on a strictly increasing clock")
    dt = np.diff(t)
    a,b = residual[:-1],residual[1:]
    length = np.where((a>0)|(b>0),dt,0.)
    crossing = ((a<0)&(b>0))|((b<0)&(a>0))
    length[crossing] *= np.maximum(a[crossing],b[crossing])/np.abs(a[crossing]-b[crossing])
    integral = length*(np.maximum(a,0.)+np.maximum(b,0.))/2
    return dict(time_s=float(length.sum()), excess_impulse_N_s_per_m=float(integral.sum()))


def measure(history, summary):
    with np.load(history,allow_pickle=False) as data:
        t = data["t"]
        drag = data["body_drag_fit"]+data["drag_viscous"]
    r = json.loads(summary.read_bytes())
    if r["aborted"] or r["steps"] != len(t) or t[-1]!=r["end_s"]:
        raise ValueError("expected the complete paired history and force summary")
    ref = BENCHMARK_FORCES
    scale = r["force"]["scale_0.5_rho_U2_D"]
    lower, upper = [(ref["drag_mean"]+sign*ref["drag_amplitude"])*scale for sign in (-1,1)]
    if not np.isclose(np.ptp(drag)/2/scale,r["force"]["cd_amplitude"],rtol=1e-13):
        raise ArithmeticError("drag range differs from the validated trajectory")
    above, below = positive_impulse(t,drag-upper), positive_impulse(t,lower-drag)
    # Recover impulse of the clipped interpolant by splitting at every bound crossing.
    edges = list(t)
    for level in (lower,upper):
        a,b=drag[:-1]-level,drag[1:]-level
        i=np.flatnonzero(((a<0)&(b>0))|((b<0)&(a>0)))
        edges.extend(t[i]+np.diff(t)[i]*a[i]/(a[i]-b[i]))
    edges=np.unique(edges)
    bounded = np.clip(np.interp(edges,t,drag),lower,upper)
    clipped=float(np.trapezoid(bounded,edges))
    impulse=float(np.trapezoid(drag,t))
    if abs(impulse-clipped-above["excess_impulse_N_s_per_m"]+below["excess_impulse_N_s_per_m"])>1e-10:
        raise ArithmeticError("signed drag impulse fails independent clipped-curve closure")
    return dict(samples=len(t),interval_s=[float(t[0]),float(t[-1])],force_scale_N_per_m=scale,
                drag_interval_N_per_m=[lower,upper],above=above,below=below,
                inside_s=float(t[-1]-t[0]-above["time_s"]-below["time_s"]),
                integrated_drag_N_s_per_m=impulse,clipped_drag_N_s_per_m=clipped)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history",type=Path)
    parser.add_argument("summary",type=Path)
    args=parser.parse_args()
    print(json.dumps(measure(args.history,args.summary),indent=2,allow_nan=False))
