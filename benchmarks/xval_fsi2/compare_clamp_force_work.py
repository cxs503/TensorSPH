"""Measure whole-body loads and interface work on the two matched FSI2 clamp histories."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_clamp_windows import compare
from run_similarity_corrected import build_case, interface_work_window, whole_body_force_window
from tensorsph.fsi2_reference import compare_body_forces


def extrema(time, pressure, viscous, scale):
    total = pressure + viscous
    values = {}
    for label, i in (("min", np.argmin(total)), ("max", np.argmax(total))):
        values[label] = dict(time_s=float(time[i]), pressure_coefficient=float(pressure[i]/scale),
                             viscous_coefficient=float(viscous[i]/scale), total_coefficient=float(total[i]/scale))
    return values


def measure(directory):
    paired = compare(directory, window_end=45)
    params = paired["controls"]["case"]
    case = build_case(params["dx"],params["u_mean"],params["c0"],params["rho_s_over_rho_f"],
                      params["Ae"],params["ramp_time"])
    source = json.loads((Path(__file__).parent/"reference/canonical/sources.json").read_text())
    results = {}
    for root,prefix in [("full_cell","reflected-outlet"),("half_cell","reflected-half-clamp")]:
        obs = paired[root]
        with np.load(directory/f"{prefix}-dx002-45s.npz",allow_pickle=False) as raw:
            time = raw["t"]
            mask = (time >= obs["start_s"]) & (time <= obs["end_s"])
            first = int(np.flatnonzero(mask)[0])
            whole = whole_body_force_window(raw,mask,case)
            work = interface_work_window(raw,first)
            if (whole["n_samples"] != obs["samples"] or work["n_steps"] != obs["samples"]-1
                    or work["end_s"] != obs["end_s"]):
                raise ValueError("load, work and displacement windows differ")
            fit = compare_body_forces(whole)
            # The original dimensional table uses 0.5 * 1000 * 1² * 0.1 = 50 N/m.
            drag_mean, drag_range = source["source_drag_mean_and_half_range_N_m"]
            published = dict(drag_mean=drag_mean, drag_amplitude=drag_range,
                             lift_amplitude=source["source_lift_mean_and_half_range_N_m"][1])
            for row in fit["rows"]:
                if not math.isclose(row["reference"], published[row["quantity"]]/50., rel_tol=1e-12):
                    raise ValueError("coefficient reference differs from the pinned dimensional table")
            scale = whole["scale_0.5_rho_U2_D"]
            peaks = {}
            for axis,coef in (("drag","cd"),("lift","cl")):
                peak = extrema(time[mask],raw[f"body_{axis}_fit"][mask],raw[f"{axis}_viscous"][mask],scale)
                amplitude = (peak["max"]["total_coefficient"]-peak["min"]["total_coefficient"])/2.
                if not math.isclose(amplitude,whole[coef+"_amplitude"],rel_tol=1e-12):
                    raise ValueError("force component extrema disagree with the whole-body half range")
                peaks[axis] = peak
            if not math.isclose(work["applied_nodal_work_J_m"]-work["wall_traction_work_J_m"],
                                work["wall_motion_difference_J_m"]+work["load_relaxation_difference_J_m"]
                                +work["raw_nodal_work_J_m"]-work["face_virtual_work_J_m"],abs_tol=1e-10):
                raise ValueError("interface work transfer terms do not close")
        results[root] = dict(tip_window_status=obs["gate"],start_s=obs["start_s"],end_s=obs["end_s"],
                             whole_body_forces=whole, coefficient_comparison=fit, extrema=peaks, interface_work=work)
    return dict(published_reference=source["sources"]["published_table"],runs=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.assets)
    if args.check_against and result != json.loads(args.check_against.read_text()):
        raise ValueError("force and work report differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
