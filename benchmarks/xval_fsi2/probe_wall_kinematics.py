"""Advance both moving-wall formulas from one saved FSI2 state and compare traction work."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import (
    build_case, coupling_window, first_tip_wall_exit, interface_work_window, load_checkpoint, particle_balance_window,
)
from tensorsph.fsi2_strong_coupling import run_fsi2_strong
from tensorsph.fsi2_turek_hron import initial_state


def probe(path, steps):
    if steps < 1:
        raise ValueError("at least one accepted step required")
    meta = torch.load(path, weights_only=True, map_location="cpu")["meta"]
    result = {"initial_settings": meta, "runs": []}
    common = None
    case = build_case(meta["dx"], meta["u_mean"], meta["c0"], meta["ratio"],
                      meta.get("ae", 5600.), meta.get("ramp_time", 1.))
    initial = initial_state(case)
    previous, restored = load_checkpoint(path, initial)
    if restored != meta or previous["t"][-1] != initial.time:
        raise ValueError("inconsistent checkpoint metadata or physical time")
    start = initial.time
    result["initial_step"] = len(previous["t"])
    for use_iterate in (False, True):
        state = deepcopy(initial)
        _, output = run_fsi2_strong(case, steps, state=state, interface_solver=meta["solver"],
                                    max_iter=meta["max_iter"], tol=meta["tol"], stop_on_abort=True,
                                    wall_velocity_from_iterate=use_iterate)
        hist = output["history"]
        times = np.asarray(hist["t"])
        if output["aborted"] or len(times) != steps:
            raise ValueError("wall kinematics trial did not complete")
        if common is not None and not np.array_equal(common, times):
            raise ValueError("accepted times differ")
        common = times
        # The restored state supplies the left endpoint of the first work increment.
        endpoints = {"t": start, "n_fluid": len(initial.fluid_pos)}
        series = {k: [endpoints.get(k, 0.)] + list(v) for k, v in hist.items()}
        work = interface_work_window(series, 0)
        result["runs"].append(dict(iterate_wall_velocity=use_iterate, work=work,
            coupling=coupling_window(hist, 0, case.beam_length),
            particle_balance=particle_balance_window(series, 0),
            peak_speed_m_s=float(np.max(hist["max_speed"])), tip_wall_exit=first_tip_wall_exit(hist, case),
            terminal_tip_m=[hist["tip_x"][-1], hist["tip_y"][-1]]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(probe(args.checkpoint, args.steps), indent=2, allow_nan=False))
