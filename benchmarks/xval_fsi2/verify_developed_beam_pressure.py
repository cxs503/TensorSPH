"""Replay two beam pressure reconstructions from the same developed FSI2 state."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import STATE_FIELDS, build_case, initial_state
from tensorsph.fsi2_strong_coupling import run_fsi2_strong

CHANNELS = ("t", "lift", "body_lift_fit", "lift_viscous", "tip_x", "tip_y",
            "coupling_converged", "beam_top_clearance_m", "beam_bottom_clearance_m")


def prepare(start, continuation, output):
    # Both files are locally generated driver checkpoints; retain numeric data only.
    a,b = [torch.load(p,weights_only=True,map_location="cpu") for p in (start,continuation)]
    if a["meta"] != b["meta"] or len(a["history"]["t"]) != 48077:
        raise ValueError("expected matching controls and the 25-second half-clamp restart")
    data = {k:v.numpy() for k,v in a["tensors"].items()}
    for key in ("time","inflow_deficit","aitken_omega"):
        data[key] = np.asarray(a[key],dtype=np.float64)
    n = len(a["history"]["t"])
    for key in CHANNELS:
        h = np.asarray(b["history"][key])
        np.testing.assert_array_equal(a["history"][key],h[:n])
        if len(h) < n+120:
            raise ValueError("continuation lacks 120 independent steps")
        data["continuous_"+key] = h[n:n+120]
    data["controls_json"] = np.asarray(json.dumps(a["meta"],sort_keys=True))
    np.savez_compressed(output,**data)


def measure(path, *, affine_comparison=False, amplification_limit=None):
    rows = []
    with np.load(path,allow_pickle=False) as z:
        control = json.loads(z["controls_json"].item())
        if not (control["half_cell_clamp"] and control["reflected_outlet"] and control["solver"] == "aitken"):
            raise ValueError("unexpected FSI2 controls")
        modes = [(True, False), (True, True)] if affine_comparison else [(False, False), (True, False)]
        if amplification_limit is not None:
            if not affine_comparison:
                raise ValueError("select affine comparison to measure a pressure amplification limit")
            modes = [(True, True), (True, True)]
        for branch, (sided, affine) in enumerate(modes):
            case = build_case(control["dx"],control["u_mean"],control["c0"],control["ratio"],control["ae"],control["ramp_time"])
            case.half_cell_clamp = case.reflected_outlet = True
            case.fluid_side_beam_pressure = sided
            case.affine_beam_pressure = affine
            case.beam_pressure_amplification_limit = amplification_limit if branch else None
            state = initial_state(case)
            for k in STATE_FIELDS:
                setattr(state,k,torch.from_numpy(z[k].copy()))
            for k in ("time","inflow_deficit","aitken_omega"):
                setattr(state,k,float(z[k].item()))
            _,run = run_fsi2_strong(case,120,state=state,interface_solver="aitken",max_iter=control["max_iter"],tol=control["tol"])
            if run["n_steps"] != 120:
                raise ValueError("developed-state replay ended before 120 accepted steps")
            h = run["history"]
            if not sided:
                for key in CHANNELS:
                    np.testing.assert_array_equal(h[key],z["continuous_"+key])
            force = np.asarray(h["body_lift_fit"]) + np.asarray(h["lift_viscous"])
            # 0.5 * 1000 kg/m³ * (0.2 m/s)^2 * 0.1 m.
            cl = force/2.
            rows.append(dict(fluid_side_only=sided, **({"affine_fit": affine} if affine_comparison else {}), channels={k:h[k] for k in CHANNELS},
                             min_cl=float(cl.min()),max_cl=float(cl.max()),
                             mean_cl=float(cl.mean()),tip_y_at_end_m=float(h["tip_y"][-1]),
                             min_wall_clearance_m=float(np.minimum(h["beam_top_clearance_m"],h["beam_bottom_clearance_m"]).min()),
                             unconverged_samples=int(np.count_nonzero(np.asarray(h["coupling_converged"])==0))))
            if amplification_limit is not None:
                rows[-1]["amplification_limit"] = case.beam_pressure_amplification_limit
    return dict(controls=control,start_s=float(rows[0]["channels"]["t"][0] - case.dt()),
                end_s=float(rows[0]["channels"]["t"][-1]),steps=120,runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--prepare",nargs=2,type=Path,metavar=("START","CONTINUATION"))
    parser.add_argument("--amplification-limit", type=float)
    parser.add_argument("--affine-comparison", action="store_true",
                        help="hold fluid-side selection fixed and switch only the pressure fit")
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    if args.prepare:
        prepare(*args.prepare,args.snapshot)
    result=measure(args.snapshot, affine_comparison=args.affine_comparison,
                   amplification_limit=args.amplification_limit)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("developed-state response differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
