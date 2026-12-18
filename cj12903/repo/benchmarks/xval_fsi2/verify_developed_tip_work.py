"""Resolve load work and transverse tip motion for the developed FSI2 histories."""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(history, summary):
    with np.load(history, allow_pickle=False) as raw:
        clock = raw["t"]
        total = raw["applied_nodal_work_J_m"]
        axial = raw["axial_load_work_J_m"]
        transverse = raw["transverse_load_work_J_m"]
        mode1 = raw["transverse_mode_1_work_J_m"]
        mode2 = raw["transverse_mode_2_work_J_m"]
        tip = raw["tip_y"]
        residual_tip = tip - raw["tip_y_mode_1_m"] - raw["tip_y_mode_2_m"]
    if any(v.shape != clock.shape or not np.isfinite(v).all()
           for v in (clock, total, axial, transverse, mode1, mode2, tip, residual_tip)):
        raise ValueError("expected finite scalar channels on the same clock")
    if len(clock) != summary["steps"] or not np.all(np.diff(clock) > 0):
        raise ValueError("invalid accepted-step clock")
    step = (summary["end_s"] - summary["start_s"]) / len(clock)
    np.testing.assert_allclose(np.diff(clock, prepend=summary["start_s"]), step,
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(clock[-1], summary["end_s"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(500 * np.ptp(tip), summary["tip_y_half_range_mm"],
                               rtol=1e-12)
    np.testing.assert_allclose(total, axial + transverse, rtol=0, atol=1e-12)
    other = transverse - mode1 - mode2
    windows = []
    for select in (clock <= 40, clock > 40, np.ones(clock.size, dtype=bool)):
        if not select.any():
            raise ValueError("expected both halves of the 35–45 second record")
        channels = {"applied": total, "axial": axial, "transverse": transverse,
                    "mode1": mode1, "mode2": mode2, "other_transverse": other}
        windows.append(dict(samples=int(select.sum()),
                            work_J_per_m={k: float(v[select].sum()) for k, v in channels.items()}))
    for key, value in windows[-1]["work_J_per_m"].items():
        np.testing.assert_allclose(sum(w["work_J_per_m"][key] for w in windows[:2]),
                                   value, rtol=0, atol=1e-12)
    return dict(windows=windows, tip_half_range_mm=500 * np.ptp(tip),
                residual_tip_std_mm=1000 * np.std(residual_tip),
                max_step_closure_J_per_m=float(np.max(abs(total - axial - transverse))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = {}
    for name in ("sides", "tip"):
        path = args.directory / f"exposed-tip-developed-{name}"
        rows[name] = measure(path.with_suffix(".npz"), json.loads(path.with_suffix(".json").read_bytes()))
    print(json.dumps(rows, indent=2, allow_nan=False))
