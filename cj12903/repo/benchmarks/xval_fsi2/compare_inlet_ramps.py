"""Compare FSI2 startup on identical accepted steps in two driver checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import build_case, first_tip_wall_exit, interface_work_window, particle_balance_window


def compare(left, right, through, *, vary="ramp_time"):
    if vary not in ("ramp_time", "iterate_wall_velocity"):
        raise ValueError("select ramp_time or iterate_wall_velocity")
    label = "inlet_ramp_s" if vary == "ramp_time" else "iterate_wall_velocity"
    if not np.isfinite(through) or through <= 0:
        raise ValueError("through must be a positive finite time in seconds")
    runs = []
    common = None
    shared_meta = None
    for blob in (left, right):
        meta = dict(blob["meta"])
        # The driver used a fixed one-second ramp before storing ramp_time.
        meta.setdefault("iterate_wall_velocity", False)
        meta.setdefault("reflected_outlet", False)
        ramp = meta.setdefault("ramp_time", 1.0)
        varied_value = meta.pop(vary)
        if shared_meta is None:
            shared_meta = meta
        elif shared_meta != meta:
            raise ValueError("case or solver settings differ between checkpoints")
        hist = blob["history"]
        times = np.asarray(hist["t"], dtype=float)
        if (not len(times) or not np.isfinite(times).all() or
                np.any(np.diff(times) <= 0) or times[-1] < through):
            raise ValueError("requested time requires a complete increasing history")
        n = int(np.searchsorted(times, through, side="right"))
        if n < 2:
            raise ValueError("requested window contains fewer than two samples")
        times = times[:n]
        if common is None:
            common = times
        elif not np.array_equal(common, times):
            raise ValueError("accepted times differ")
        result = {label: varied_value}
        for field in ("tip_x", "tip_y", "max_speed", "coupling_converged"):
            values = np.asarray(hist[field][:n])
            if values.shape != times.shape or not np.isfinite(values).all():
                raise ValueError(f"incomplete {field} history")
            if field == "coupling_converged":
                result["unconverged_steps"] = int(np.count_nonzero(values == 0))
            elif field == "max_speed":
                result["peak_particle_speed_m_s"] = float(values.max())
            else:
                result[field] = {"min_m": float(values.min()), "max_m": float(values.max())}
        case = build_case(meta["dx"], meta["u_mean"], meta["c0"], meta["ratio"],
                          meta.get("ae", 5600.), ramp)
        result["first_tip_wall_exit"] = first_tip_wall_exit(
            {"t": times, "tip_y": hist["tip_y"][:n]}, case)
        prefix = {k: v[:n] for k, v in hist.items()}
        result["particle_balance"] = particle_balance_window(prefix, 0)
        if vary == "iterate_wall_velocity":
            result["work"] = interface_work_window(prefix, 0)
        runs.append(result)
    if runs[0][label] == runs[1][label]:
        raise ValueError(f"{vary} is identical")
    return {"matched_solver_settings": shared_meta, "requested_end_s": through,
            "start_s": float(common[0]), "end_s": float(common[-1]),
            "samples": len(common), "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--through", type=float, required=True)
    parser.add_argument("--vary", choices=["ramp_time", "iterate_wall_velocity"], default="ramp_time")
    args = parser.parse_args()
    checkpoints = [torch.load(p, map_location="cpu", weights_only=True)
                   for p in (args.first, args.second)]
    print(json.dumps(compare(*checkpoints, args.through, vary=args.vary), indent=2, allow_nan=False))
