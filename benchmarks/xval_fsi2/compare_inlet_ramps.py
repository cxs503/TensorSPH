"""Compare FSI2 startup on identical accepted steps in two driver checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import build_case, first_tip_wall_exit


def compare(left, right, through):
    if not np.isfinite(through) or through <= 0:
        raise ValueError("through must be a positive finite time in seconds")
    runs = []
    common = None
    shared_meta = None
    for blob in (left, right):
        meta = dict(blob["meta"])
        # The driver used a fixed one-second ramp before storing ramp_time.
        ramp = meta.pop("ramp_time", 1.0)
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
        result = {"inlet_ramp_s": ramp}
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
        runs.append(result)
    if runs[0]["inlet_ramp_s"] == runs[1]["inlet_ramp_s"]:
        raise ValueError("inlet ramps are identical")
    return {"matched_solver_settings": shared_meta, "requested_end_s": through,
            "start_s": float(common[0]), "end_s": float(common[-1]),
            "samples": len(common), "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fast", type=Path)
    parser.add_argument("published", type=Path)
    parser.add_argument("--through", type=float, required=True)
    args = parser.parse_args()
    checkpoints = [torch.load(p, map_location="cpu", weights_only=True)
                   for p in (args.fast, args.published)]
    print(json.dumps(compare(*checkpoints, args.through), indent=2, allow_nan=False))
