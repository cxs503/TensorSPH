"""Verify full FSI2 pressure-reconstruction histories against published tip and force references."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_similarity_corrected import build_case, tip_comparison, whole_body_force_window, window_stats
from tensorsph.fsi2_reference import compare_body_forces
from tensorsph.fsi2_strong_coupling import run_fsi2_strong
from tensorsph.fsi2_similarity import similarity_report


MODES = {
    "similarity_corrected_fluid-side-all-dx002": (False, False, None),
    "similarity_corrected_fluid-side-mean-dx002": (True, False, None),
    "similarity_corrected_fluid-side-limited-dx002": (True, True, 2.),
}


def measure(base, mode, *, trapezoidal=False, deformed_faces=False, end=25., start=15.):
    if not 0 <= start < end:
        raise ValueError("measurement start must precede the requested end")
    report = json.loads(base.with_suffix(".json").read_bytes())
    cfg, run = report["case"], report["run"]
    expected = {"dx": .02, "u_mean": .2, "c0": 5., "Ae": 1400.,
                "rho_s_over_rho_f": 10., "half_cell_clamp": True, "ramp_time": 10.}
    if cfg.get("exposed_tip_pressure", False):
        raise ValueError("expected the archived lateral-face pressure setup")
    if any(cfg[k] != value for k, value in expected.items()) or cfg.get("trapezoidal_beam_traction", False) != trapezoidal:
        raise ValueError("spacing, clamp, load weights or material controls differ")
    if cfg.get("deformed_face_pressure", False) != deformed_faces:
        raise ValueError("deformed-face pressure setting differs")
    switches = (cfg.get("fluid_side_beam_pressure", False), cfg.get("affine_beam_pressure", False),
                cfg.get("beam_pressure_amplification_limit"))
    controls = dict(reflected_outlet=True, solver="aitken", max_iter=6, tol=.001,
                    fluid_wall_friction=0., rotating_beam_faces=False, use_beam_pair_load=False,
                    lattice_beam_support=False, lattice_cylinder_support=False,
                    iterate_wall_velocity=False, reconstruct_channel_shear=False)
    if switches != mode or any(run[k] != value for k,value in controls.items()):
        raise ValueError("pressure reconstruction or coupling controls differ")
    case = build_case(.02,.2,5.,10.,1400.,10.)
    groups = similarity_report(case)
    if not groups["passed"] or not report["similarity"]["passed"] or run["t_end_requested"] != end:
        raise ValueError("dimensionless groups or requested duration differ")
    with np.load(base.with_suffix(".npz"),allow_pickle=False) as h:
        t = h["t"]
        if not len(t) or len(t) != run["completed_steps"]:
            raise ValueError("history length does not match completed step count")
        np.testing.assert_allclose(t, case.dt()*np.arange(1,len(t)+1), atol=1.e-9, rtol=0.)
        expected_steps = round(end/case.dt())
        if run["requested_steps"] != expected_steps or (not run["aborted"] and len(t) != expected_steps):
            raise ValueError("unexplained incomplete run")
        selected = t >= start
        row = dict(accepted_steps=len(t),end_s=float(t[-1]),aborted=run["aborted"],window_samples=int(selected.sum()))
        # Retain a decimated display trace; all scores use the full time grid.
        stride = max(1, round(.1/case.dt()))
        indices = np.unique(np.r_[np.arange(0, len(t), stride), len(t)-1])
        row["tip_trace"] = [[float(t[i]),1000.*float(h["tip_y"][i])] for i in indices
                            if np.isfinite(h["tip_y"][i])]
        if run["aborted"]:
            return dict(**row, score="withheld", reason="integration aborted")
        for key in ("tip_x","tip_y","max_speed","beam_top_clearance_m","beam_bottom_clearance_m",
                    "coupling_converged","body_drag_fit","body_lift_fit","drag_viscous","lift_viscous"):
            if h[key].shape != t.shape or not np.isfinite(h[key]).all():
                raise ValueError("incomplete physical channel: "+key)
        stats = window_stats(h,start)
        gate = tip_comparison(h,stats,case,groups,False)
        forces = whole_body_force_window(h,selected,case)
        for k in ("tip_x_amplitude","tip_y_amplitude"):
            np.testing.assert_allclose(stats[k],report["window"][k],rtol=1.e-13)
        for k in ("cd_mean","cl_mean","cd_amplitude","cl_amplitude"):
            np.testing.assert_allclose(forces[k],report["whole_body_forces"][k],rtol=1.e-13)
        if gate["status"] != report["gate"]["status"]:
            raise ValueError("recomputed periodicity gate differs")
        clearance = np.minimum(h["beam_top_clearance_m"],h["beam_bottom_clearance_m"])
        return dict(**row, score=gate["status"], gate=gate, first_sample_s=float(t[selected][0]),
                    tip_y_amplitude_mm=1000.*stats["tip_y_amplitude"], force=forces,
                    force_comparison=compare_body_forces(forces), min_clearance_m=float(clearance.min()),
                    unconverged_samples=int(np.count_nonzero(h["coupling_converged"][selected]==0)))


def verify_startup(directory, steps=120, *, modes=None, trapezoidal_names=(), deformed_names=()):
    """Replay from rest independently of the chunked driver and saved restart."""
    for name, (sided, affine, limit) in (MODES if modes is None else modes).items():
        case = build_case(.02,.2,5.,10.,1400.,10.)
        case.half_cell_clamp = case.reflected_outlet = True
        case.trapezoidal_beam_traction = name in trapezoidal_names
        case.deformed_face_pressure = name in deformed_names
        case.fluid_side_beam_pressure = sided
        case.affine_beam_pressure = affine
        case.beam_pressure_amplification_limit = limit
        _, run = run_fsi2_strong(case,steps,interface_solver="aitken",max_iter=6,tol=.001)
        if run["aborted"] or run["n_steps"] != steps:
            raise ValueError("startup replay ended prematurely")
        with np.load((directory/name).with_suffix(".npz"),allow_pickle=False) as h:
            for key in ("t","tip_y","body_lift_fit","lift_viscous","beam_top_clearance_m","beam_bottom_clearance_m"):
                np.testing.assert_allclose(run["history"][key], h[key][:steps], atol=1.e-12, rtol=0.)


def study(directory, *, modes=None, trapezoidal_names=(), deformed_names=(), end=25., start=15.):
    refs = json.loads((Path(__file__).parent/"reference/canonical/sources.json").read_bytes())
    return dict(tip_reference_mm=refs["source_tip_half_range_mm"][1],
                published_table=refs["sources"]["published_table"],
                runs={name:measure(directory/name, mode, trapezoidal=name in trapezoidal_names, deformed_faces=name in deformed_names, end=end, start=start)
                      for name, mode in (MODES if modes is None else modes).items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--check-against",type=Path)
    parser.add_argument("--verify-startup",action="store_true",help="independently replay the first 120 steps of each trajectory")
    modes_group = parser.add_mutually_exclusive_group()
    modes_group.add_argument("--compare-deformed-faces", action="store_true",
                             help="compare reference-span and current-face pressure quadratures")
    modes_group.add_argument("--compare-fluid-side-quadrature", action="store_true",
                        help="compare uniform and trapezoidal load lengths with fluid-side mean pressure")
    parser.add_argument("--window", nargs=2, type=float, default=(15.,25.), metavar=("START", "END"),
                        help="score histories integrated to END from the first sample at or after START")
    args = parser.parse_args()
    modes = MODES
    trapezoidal_names = ()
    deformed_names = ()
    if args.compare_fluid_side_quadrature:
        uniform = "similarity_corrected_fluid-side-mean-dx002"
        trapezoidal = "similarity_corrected_fluid-side-mean-trapezoid-dx002"
        modes = {uniform: MODES[uniform], trapezoidal: MODES[uniform]}
        trapezoidal_names = (trapezoidal,)
    elif args.compare_deformed_faces:
        previous = "similarity_corrected_fluid-side-mean-trapezoid-dx002"
        current = "similarity_corrected_deformed-face-dx002"
        modes = {previous: (True, False, None), current: (True, False, None)}
        trapezoidal_names = (previous,current)
        deformed_names = (current,)
    if args.verify_startup:
        verify_startup(args.directory, modes=modes, trapezoidal_names=trapezoidal_names, deformed_names=deformed_names)
    result = study(args.directory, modes=modes, trapezoidal_names=trapezoidal_names, deformed_names=deformed_names,
                   start=args.window[0], end=args.window[1])
    if args.compare_deformed_faces:
        from compare_quadrature_lift_extrema import partition
        for name, row in result["runs"].items():
            if row["aborted"]:
                continue
            with np.load(args.directory/(name+".npz"), allow_pickle=False) as history:
                mask = history["t"] >= args.window[0]
                channels = [history[key][mask] for key in ("t", "lift", "body_lift_fit", "lift_viscous")]
            row["lift_extrema"] = partition(*channels, row["force"]["scale_0.5_rho_U2_D"])
            np.testing.assert_allclose(row["lift_extrema"]["amplitude_cl"],
                                       row["force"]["cl_amplitude"], rtol=1.e-13)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("pressure window differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
