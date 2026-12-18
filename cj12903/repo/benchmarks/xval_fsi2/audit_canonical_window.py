"""Re-evaluate a complete similarity-driver FSI2 history at the published inlet conditions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from run_similarity_corrected import (
    build_case, coupling_window, first_tip_wall_exit, particle_balance_window, tip_comparison,
    tip_frequency_window, whole_body_force_window, window_stats,
)
from tensorsph.fsi2_similarity import similarity_report


def audit(info, history):
    return audit_window(info, history, 30, 50)


def audit_window(info, history, start_advective, end_advective):
    """Audit a specified window in D/U on an uninterrupted startup-to-end record."""
    if not 0 <= start_advective < end_advective:
        raise ValueError("expected an increasing measurement window")
    conf, run = info["case"], info["run"]
    case = build_case(conf["dx"], conf["u_mean"], conf["c0"], conf["rho_s_over_rho_f"],
                      conf["Ae"], conf["ramp_time"])
    sim = similarity_report(case)
    if not sim["passed"] or not math.isclose(conf["ramp_time"], 2 / conf["u_mean"]):
        raise ValueError("expected benchmark material groups and rescaled inlet ramp")
    physical = dict(beam_E=case.beam_E, beam_rho=case.beam_rho,
                    beam_length=case.beam_length, beam_thickness=case.beam_thickness,
                    viscosity=case.viscosity, Re=case.reynolds(), u_max_inlet=case.inlet_u_max)
    for name, expected in physical.items():
        if not math.isclose(conf[name], expected, rel_tol=1e-9):
            raise ValueError(f"inconsistent physical metadata for {name}")
    t = np.asarray(history["t"])
    if (run["aborted"] or not len(t) or len(t) != run["requested_steps"] or
            not np.allclose(t, conf["dt"]*np.arange(1, len(t)+1), rtol=0, atol=1e-9)):
        raise ValueError("expected a complete contiguous startup-to-end trajectory")
    start = info["window"]["t_start"]
    advective_time = case.cylinder_d / conf["u_mean"]
    end = end_advective * advective_time
    if (not math.isclose(start, start_advective * advective_time) or
            not math.isclose(run["t_end_requested"], end) or
            len(t) != round(end / conf["dt"]) or not t[0] <= start < t[-1]):
        window_name = "canonical measurement window" if (start_advective, end_advective) == (30, 50) else "measurement window"
        raise ValueError(f"expected the {window_name} at {start_advective} to {end_advective} D/U")
    for name in ("tip_x", "tip_y", "max_speed", "n_fluid"):
        values = np.asarray(history[name])
        if values.shape != t.shape or not np.isfinite(values).all():
            raise ValueError(f"incomplete or nonfinite history for {name}")
    first = int(np.searchsorted(t, start))
    measured = window_stats(history, start)
    gate = tip_comparison(history, measured, case, sim, False)
    result = dict(case=conf, run=run, window=measured, gate=gate,
                  frequency=tip_frequency_window(history, first, case, gate),
                  particle_balance=particle_balance_window(history, first),
                  coupling=coupling_window(history, first, case.beam_length),
                  peak_particle_speed_m_s=float(np.max(history["max_speed"][first:])))
    event = first_tip_wall_exit(history, case)
    if event:
        intervals = {}
        for label, lower, upper in (("before", event["time_s"]-.25, event["time_s"]),
                                    ("after", event["time_s"], event["time_s"]+.25)):
            mask = (t >= lower) & (t < upper)
            if not mask.any():
                continue
            idx = np.flatnonzero(mask)
            intervals[label] = dict(start_s=float(t[idx[0]]), end_s=float(t[idx[-1]]),
                                    first_particles=int(history["n_fluid"][idx[0]]),
                                    last_particles=int(history["n_fluid"][idx[-1]]),
                                    peak_speed_m_s=float(np.max(history["max_speed"][mask])),
                                    whole_body_forces=whole_body_force_window(history, mask, case))
        result["wall_exit_intervals"] = intervals
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("trajectory", type=Path)
    args = parser.parse_args()
    with np.load(args.trajectory) as history:
        print(json.dumps(audit(json.loads(args.metadata.read_text()), history), indent=2, allow_nan=False))
