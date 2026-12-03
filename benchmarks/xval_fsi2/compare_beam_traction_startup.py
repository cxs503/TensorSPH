"""Compare matched FSI2 startups to the archived half-clamp trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(directory, baseline):
    with np.load(baseline, allow_pickle=False) as original:
        times = original["t"][:240]
        data = {}
        for arm in ("uniform", "trapezoidal"):
            with np.load(directory / f"similarity_corrected_{arm}.npz", allow_pickle=False) as run:
                if not np.array_equal(run["t"], times):
                    raise ValueError("startup times differ from the independent 240-step history")
                data[arm] = {}
                for field in ("lift", "tip_y", "face_virtual_work_J_m", "raw_nodal_work_J_m"):
                    values = run[field]
                    if values.shape != times.shape or not np.isfinite(values).all():
                        raise ValueError(f"{arm} has invalid {field}")
                    if arm == "uniform" and not np.array_equal(values, original[field][:len(times)]):
                        raise ValueError(f"legacy control differs from archived history in {field}")
                    data[arm][field] = values
    result = dict(samples=len(times), last_time_s=float(times[-1]), arms={})
    for arm, signals in data.items():
        result["arms"][arm] = dict(peak_abs_beam_pressure_lift_n_m=float(abs(signals["lift"]).max()),
                                   final_tip_y_m=float(signals["tip_y"][-1]),
                                   max_virtual_work_mismatch_j_m=float(abs(signals["face_virtual_work_J_m"]-
                                                                           signals["raw_nodal_work_J_m"]).max()))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("baseline", type=Path)
    args = p.parse_args()
    print(json.dumps(measure(args.directory, args.baseline), indent=2, allow_nan=False))
