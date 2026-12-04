"""Switch the beam pressure integral on a common 35 s Aitken checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import STATE_FIELDS, build_case, initial_state
from tensorsph.fsi2_modal import transverse_tip_projection
from tensorsph.fsi2_strong_coupling import run_fsi2_strong


def measure(archive, *, compare_tip=False):
    case = build_case(.02,.2,5.,10.,1400.,10.)
    case.half_cell_clamp = case.reflected_outlet = case.fluid_side_beam_pressure = True
    case.trapezoidal_beam_traction = True
    prefix = "fluid-side-mean-trapezoid-dx002"
    with np.load(archive/("similarity_corrected_"+prefix+".npz"),allow_pickle=False) as data:
        history = {k:data[k] for k in data.files}
    _, weights = transverse_tip_projection(case)
    runs=[]
    count=240
    for enabled in (False,True):
        current = compare_tip or enabled
        case.exposed_tip_pressure = compare_tip and enabled
        state=initial_state(case)
        case.deformed_face_pressure=current
        with np.load(archive/(prefix+"-35s-state.npz"),allow_pickle=False) as data:
            assert bool(data['trapezoidal'].item())
            for key in STATE_FIELDS:
                setattr(state,key,torch.from_numpy(data[key].copy()))
            for key in ("time","inflow_deficit","aitken_omega"):
                setattr(state,key,float(data[key].item()))
        start=int(np.searchsorted(history['t'],state.time))
        if history['t'][start] != state.time or abs(state.time-35.) > case.dt()/2:
            raise ValueError("expected the archived 35 second start")
        _,run=run_fsi2_strong(case,count,interface_solver="aitken",max_iter=6,tol=.001,
                              state=state,tip_mode_weights=weights)
        h=run['history']
        if run['aborted'] or run['n_steps']!=count:
            raise ValueError("incomplete pressure window")
        if not current:
            if h.keys()!=history.keys():
                raise ValueError("archived channels differ")
            for key,values in h.items():
                np.testing.assert_array_equal(values,history[key][start+1:start+1+count],err_msg=key)
        total=np.asarray(h['body_lift_fit'])+h['lift_viscous']
        beam=np.asarray(h['lift'])
        runs.append(dict(current_faces=current,steps=count,start_s=float(history['t'][start]),
                         end_s=float(h['t'][-1]),total_lift_min=float(total.min()),total_lift_max=float(total.max()),
                         total_lift_half_range_cl=float(np.ptp(total)/4.),beam_lift_half_range_cl=float(np.ptp(beam)/4.),
                         terminal_tip_y_m=float(h['tip_y'][-1])))
    if compare_tip:
        previous = json.loads((archive/"deformed-face-pressure-window.json").read_bytes())
        if runs[0] != previous[1]:
            raise ArithmeticError("side-face control differs from its independently archived replay")
        for enabled, row in zip((False,True),runs,strict=True):
            row["exposed_tip_pressure"] = enabled
    return runs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument("--compare-tip",action="store_true")
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.archive,compare_tip=args.compare_tip)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("pressure replay differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
