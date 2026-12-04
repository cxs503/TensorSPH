"""Recover beam-station pressure at the independently archived 35–45 s lift extrema."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from run_similarity_corrected import STATE_FIELDS, build_case, initial_state
from tensorsph import fsi2_strong_coupling as coupling
from tensorsph.fsi2_modal import transverse_tip_projection


def measure(snapshot, history):
    case = build_case(.02, .2, 5., 10., 1400., 10.)
    case.half_cell_clamp = case.reflected_outlet = case.fluid_side_beam_pressure = True
    state = initial_state(case)
    with np.load(snapshot, allow_pickle=False) as data:
        case.trapezoidal_beam_traction = bool(data["trapezoidal"].item())
        for key in STATE_FIELDS:
            setattr(state, key, torch.from_numpy(data[key].copy()))
        for key in ("time", "inflow_deficit", "aitken_omega"):
            setattr(state, key, float(data[key].item()))
    _, weights = transverse_tip_projection(case)
    with np.load(history, allow_pickle=False) as data:
        arrays = {k:data[k] for k in data.files}
    t = arrays["t"]
    start = int(np.searchsorted(t, state.time))
    if t[start] != state.time or abs(state.time-35.) > case.dt()/2 or abs(t[-1]-45.) > case.dt()/2:
        raise ValueError("expected the archived 35 s checkpoint and complete 45 s trajectory")
    total = arrays["body_lift_fit"] + arrays["lift_viscous"]
    selected = np.flatnonzero(t >= 35.)
    lo, hi = [int(selected[select(total[selected])]) for select in (np.argmin, np.argmax)]
    if min(lo,hi) <= start:
        raise ValueError("an extremum predates the restart")
    capture_times = {float(t[i-1]) for i in (lo,hi)}
    sites = {}
    original = coupling._fluid_load

    def record(state, *args, **kwargs):
        result = original(state, *args, **kwargs)
        if state.time in capture_times:
            upper, lower = result["f_beam"][:,1].detach().numpy().reshape(2,-1)
            sites[state.time] = upper + lower
        return result

    stop = max(lo,hi)
    with patch.object(coupling, "_fluid_load", record):
        while start < stop:
            count = min(500, stop-start)
            state, run = coupling.run_fsi2_strong(case,count,interface_solver="aitken",max_iter=6,
                        tol=.001,state=state,tip_mode_weights=weights)
            if run["aborted"] or run["n_steps"] != count or arrays.keys() != run["history"].keys():
                raise ValueError("incomplete restart history")
            for key, values in run["history"].items():
                np.testing.assert_array_equal(values,arrays[key][start+1:start+1+count],err_msg=key)
            start += count
    endpoints = [sites[t[i-1]] for i in (lo,hi)]
    np.testing.assert_allclose([v.sum() for v in endpoints],arrays["lift"][[lo,hi]],atol=1e-11,rtol=1e-13)
    parts = (endpoints[1]-endpoints[0])/4.  # half-difference / force scale (2 N/m)
    x = np.linspace(0.,1.,len(parts))
    thirds = [float(s.sum()) for s in np.split(parts,np.searchsorted(x,[1/3,2/3]))]
    return dict(trapezoidal=case.trapezoidal_beam_traction, minimum_s=float(t[lo]),maximum_s=float(t[hi]),
                total_half_range_cl=float((total[hi]-total[lo])/4),beam_thirds_cl=thirds,
                station_cl=[[float(a),float(b)] for a,b in zip(x,parts,strict=True)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot",type=Path)
    p.add_argument("history",type=Path)
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    result = measure(args.snapshot,args.history)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("station lift replay differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
