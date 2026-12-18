"""Recover the contribution of cylinder pressure to the first post-restart lift peak."""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(baseline, changed, scale, *, end=35.4):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("force scale must be finite and positive")
    native_time, replay_time = baseline["t"], changed["t"]
    if not np.all(np.diff(native_time)>0.) or not np.all(np.diff(replay_time)>0.):
        raise ValueError("trajectory times must be strictly increasing")
    # The 35 s checkpoint already contains the first accepted sample at or
    # after 35 s. Support either the full replay or its newly computed tail.
    first = int(np.searchsorted(native_time,35.)) + 1
    stop = int(np.searchsorted(native_time,end,side="right"))
    t = native_time[first:stop]
    if not len(t):
        raise ValueError("empty baseline window")
    offset = int(np.searchsorted(replay_time, t[0]))
    end_index = int(np.searchsorted(replay_time,end,side="right"))
    if not np.array_equal(replay_time[offset:end_index],t):
        raise ValueError("expected all newly accepted samples through the requested endpoint")
    old, new = slice(first,stop), slice(offset,end_index)
    for key in ("tip_x","tip_y","drag","lift","drag_viscous","lift_viscous","n_fluid"):
        if not np.array_equal(baseline[key][old],changed[key][new]):
            raise ValueError(f"non-cylinder history changed in {key}")
    result = dict(samples=len(t), start_s=float(t[0]), end_s=float(t[-1]), force_scale_n_m=scale)
    for axis in ("drag","lift"):
        beam = changed[axis][new]/scale
        viscous = changed[axis+"_viscous"][new]/scale
        old_pressure = baseline["body_"+axis+"_fit"][old]/scale
        new_pressure = changed["body_"+axis+"_fit"][new]/scale
        total = new_pressure + viscous
        index = int(total.argmax())
        result[axis] = dict(max_coefficient_change=float(np.abs(new_pressure-old_pressure).max()),
                            peak_time_s=float(t[index]), new_peak=float(total[index]),
                            old_at_new_peak=float(old_pressure[index]+viscous[index]),
                            cylinder_pressure_at_peak=float(new_pressure[index]-beam[index]),
                            beam_pressure_at_peak=float(beam[index]), viscous_at_peak=float(viscous[index]))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("replay",type=Path)
    args=p.parse_args()
    rows={}
    for root,original in (("full","reflected-outlet"),("half","reflected-half-clamp")):
        with np.load(args.assets/f"{original}-dx002-45s.npz",allow_pickle=False) as a, \
             np.load(args.replay/f"similarity_corrected_plane-{root}.npz",allow_pickle=False) as b:
            meta=json.loads((args.assets/f"{original}-dx002-45s.json").read_text())
            scale=meta["whole_body_forces"]["scale_0.5_rho_U2_D"]
            rows[root]=measure(a,b,scale)
    print(json.dumps(rows,indent=2,allow_nan=False))
