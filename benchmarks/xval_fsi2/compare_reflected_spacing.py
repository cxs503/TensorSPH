"""Compare reflected-outlet FSI2 spacing on a complete, common ten-second window."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_similarity_corrected import (build_case, coupling_window, interface_work_window,
                                     particle_balance_window, tip_comparison, tip_frequency_window,
                                     whole_body_force_window, window_stats)
from tensorsph.fsi2_reference import compare_body_forces
from tensorsph.fsi2_similarity import similarity_report


def compare(directory, end, *, half_cell_clamp=False):
    prefix = "reflected-half-clamp" if half_cell_clamp else "reflected-outlet"
    coarse = f"{prefix}-dx002-{end}s"
    fine = f"{prefix}-dx001-{end}s"
    info = json.loads((directory/(coarse+".json")).read_text())
    conf, run = info["case"], info["run"]
    controls_name = "reflected-half-clamp-dx001-controls.json" if half_cell_clamp else fine+"-controls.json"
    meta = json.loads((directory/controls_name).read_text())
    conditions = dict(c0=conf["c0"], ratio=conf["rho_s_over_rho_f"], ae=conf["Ae"],
                      ramp_time=conf["ramp_time"], u_mean=conf["u_mean"])
    options = ("solver","max_iter","tol","reflected_outlet","rotating_beam_faces","use_beam_pair_load",
               "reconstruct_channel_shear","fluid_wall_friction","lattice_beam_support",
               "lattice_cylinder_support","iterate_wall_velocity")
    conditions.update({k:run[k] for k in options})
    default_traction = all(
        not record.get("fluid_side_beam_pressure", False)
        and not record.get("affine_beam_pressure", False)
        and record.get("beam_pressure_amplification_limit") is None
        and not record.get("trapezoidal_beam_traction", False)
        for record in (meta, conf)
    )
    if (conditions != {k:meta[k] for k in conditions} or not meta["reflected_outlet"]
            or meta["dx"] != .01 or conf["dx"] != .02 or conf.get("half_cell_clamp",False) != half_cell_clamp
            or meta.get("half_cell_clamp",False) != half_cell_clamp
            or not default_traction):
        raise ValueError("expected matching clamps, numerical controls and declared spacing")
    if half_cell_clamp:
        conditions["half_cell_clamp"] = True
    source = json.loads((Path(__file__).parent/"reference/canonical/sources.json").read_text())
    rows = []
    for name, dx in ((coarse,.02),(fine,.01)):
        case = build_case(dx,meta["u_mean"],meta["c0"],meta["ratio"],meta["ae"],meta["ramp_time"])
        case.half_cell_clamp = half_cell_clamp
        groups = similarity_report(case)
        if not groups["passed"]:
            raise ValueError("prescribed dimensionless groups differ")
        with np.load(directory/(name+".npz"), allow_pickle=False) as h:
            t = h["t"]
            # Each solver rounds end/dt to its nearest accepted step.
            if len(t) != round(end/case.dt()) or not np.allclose(t,case.dt()*np.arange(1,len(t)+1),rtol=0,atol=1.e-9):
                raise ValueError("incomplete or inconsistent time history")
            if any(h[k].shape != t.shape or not np.isfinite(h[k]).all() for k in ("tip_x","tip_y","max_speed","n_fluid")):
                raise ValueError("invalid physical history")
            stats = window_stats(h,end-10.)
            gate = tip_comparison(h,stats,case,groups,False)
            first = int(np.searchsorted(t,end-10.))
            force = whole_body_force_window(h,t>=end-10.,case)
            work = interface_work_window(h,first)
            if force["n_samples"] != stats["n_samples"] or work["n_steps"] != stats["n_samples"]-1:
                raise ValueError("window samples are incomplete")
            balance = particle_balance_window(h,first)
            frequency = tip_frequency_window(h,first,case,gate)
            if name == coarse and info["window"]["t_start"] == end-10.:
                for key in ("tip_x_amplitude","tip_y_amplitude"):
                    np.testing.assert_allclose(stats[key],info["window"][key],rtol=1e-13)
            tip_ref = source["source_tip_half_range_mm"][1]/1000.
            clearance = np.minimum(h["beam_top_clearance_m"],h["beam_bottom_clearance_m"])
            if not np.isfinite(clearance).all():
                raise ValueError("wall clearance must cover all accepted times")
            crossings = np.flatnonzero(clearance < 0.)
            first_wall = gate["beam_wall_history"]["first_observed_exit"]
            if bool(len(crossings)) != (first_wall is not None):
                raise ValueError("beam wall exit disagrees with clearance history")
            crossing = None
            if len(crossings):
                i = int(crossings[0])
                if i == 0 or t[i] != first_wall["time_s"]:
                    raise ValueError("first exit is not bracketed")
                crossing = dict(last_inside_s=float(t[i-1]),first_outside_s=float(t[i]),
                                last_clearance_m=float(clearance[i-1]),first_clearance_m=float(clearance[i]))
            rows.append(dict(wall_crossing_interval=crossing, dx_m=dx,dt_s=case.dt(),accepted_steps=len(t),first_sample_s=float(t[first]),
                             end_s=float(t[-1]),window=stats,tip_gate=gate,frequency=frequency,
                             measured_minus_reference_tip_y_mm=1000.*(stats["tip_y_amplitude"]-tip_ref),
                             coupling=coupling_window(h,first,case.beam_length),particle_balance=balance,
                             body_force=force,force_comparison=compare_body_forces(force),interface_work=work))
    return dict(end_s=end,controls=conditions,source=source["sources"]["published_table"],
                reference_tip_y_mm=source["source_tip_half_range_mm"][1],runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("--end",type=int,choices=(25,35,45),required=True)
    p.add_argument("--half-cell-clamp", action="store_true", help="compare both particle spacings using a half-cell clamp")
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    result = compare(args.assets,args.end,half_cell_clamp=args.half_cell_clamp)
    if args.check_against and result != json.loads(args.check_against.read_text()):
        raise ValueError("matched window differs from its archive")
    print(json.dumps(result,indent=2,allow_nan=False))
