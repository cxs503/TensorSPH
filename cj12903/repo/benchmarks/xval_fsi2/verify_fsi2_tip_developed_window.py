"""Run the free-end pressure comparison from a common developed checkpoint to 45 s."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import (STATE_FIELDS, build_case, initial_state, tip_comparison,
                                       whole_body_force_window, window_stats)
from tensorsph.fsi2_modal import transverse_tip_projection
from tensorsph.fsi2_reference import compare_body_forces
from tensorsph.fsi2_similarity import similarity_report
from tensorsph.fsi2_strong_coupling import run_fsi2_strong


def developed_state(archive, with_tip):
    case = build_case(.02,.2,5.,10.,1400.,10.)
    case.reflected_outlet = case.half_cell_clamp = True
    case.trapezoidal_beam_traction = case.fluid_side_beam_pressure = case.deformed_face_pressure = True
    case.exposed_tip_pressure = with_tip
    state = initial_state(case)
    with np.load(archive/"fluid-side-mean-trapezoid-dx002-35s-state.npz",allow_pickle=False) as snap:
        if not snap["trapezoidal"].item():
            raise ValueError("expected the reference-span trapezoidal checkpoint")
        for key in STATE_FIELDS:
            setattr(state,key,torch.from_numpy(snap[key].copy()))
        for key in ("time","inflow_deficit","aitken_omega"):
            setattr(state,key,float(snap[key].item()))
    return case, state


def measure(archive, with_tip, history_file):
    case, state = developed_state(archive, with_tip)
    start = state.time
    stop = round((45.-start)/case.dt())
    control, = (r for r in json.loads((archive/"exposed-tip-35s-window.json").read_bytes())
                if r["exposed_tip_pressure"] == with_tip)
    if start != control["start_s"] or control["steps"] != 240:
        raise ValueError("expected the independent 35 s control")
    _, weights = transverse_tip_projection(case)
    hist = {}
    done = 0
    while done < stop:
        count = min(240 if not done else 500,stop-done)
        state,run = run_fsi2_strong(case,count,state=state,interface_solver="aitken",max_iter=6,tol=.001,
                                    tip_mode_weights=weights)
        for key,values in run["history"].items():
            hist.setdefault(key,[]).extend(values)
        done += run["n_steps"]
        if done == 240:
            total = np.array(hist["body_lift_fit"]) + hist["lift_viscous"]
            actual = [hist["t"][-1],hist["tip_y"][-1],total.min(),total.max(),np.ptp(hist["lift"])/4]
            keys = ["end_s","terminal_tip_y_m","total_lift_min","total_lift_max","beam_lift_half_range_cl"]
            np.testing.assert_array_equal(actual,[control[k] for k in keys])
        if run["aborted"]:
            if done < 240:
                raise ValueError("aborted before reproducing the archived prefix")
            break
        if run["n_steps"] != count:
            raise ArithmeticError("incomplete accepted-step chunk")
    t = np.asarray(hist["t"])
    np.testing.assert_allclose(t,start + case.dt()*np.arange(1,done+1),rtol=0.,atol=1.e-9)
    if not run["aborted"] and abs(t[-1]-45.) > case.dt()/2:
        raise ArithmeticError("missed target clock")
    gates = tip_comparison(hist,window_stats(hist,start),case,similarity_report(case),run["aborted"])
    force = whole_body_force_window(hist,t>start,case)
    np.savez_compressed(history_file,**{k:np.asarray(v) for k,v in hist.items()})
    return dict(exposed_tip_pressure=with_tip,start_s=start,end_s=t[-1],steps=done,verified_prefix_steps=240,
                aborted=run["aborted"],unconverged_steps=hist["coupling_converged"].count(0),
                tip_y_half_range_mm=500*float(np.ptp(hist["tip_y"])),tip_gate=gates,
                force=force,force_reference=compare_body_forces(force))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--with-tip",action="store_true")
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.archive,args.with_tip,args.history)
    if args.check_against and result!=json.loads(args.check_against.read_bytes()):
        raise ValueError("developed force or displacement window differs")
    print(json.dumps(result,indent=2,allow_nan=False))
