"""Replay the adaptive cylinder observer against the independently archived linear run."""

import argparse
import json
from pathlib import Path

import numpy as np

from tensorsph.fsi2_modal import transverse_tip_projection
from tensorsph.fsi2_strong_coupling import run_fsi2_strong
from verify_fsi2_tip_developed_window import developed_state


def measure(archive, amplification_limit=None):
    case, state = developed_state(archive, False)
    case.cylinder_load_arm = "quadratic_affine"
    case.cylinder_pressure_amplification_limit = amplification_limit
    _, weights = transverse_tip_projection(case)
    _, run = run_fsi2_strong(
        case,
        240,
        state=state,
        interface_solver="aitken",
        max_iter=6,
        tol=0.001,
        tip_mode_weights=weights,
    )
    if run["aborted"] or run["n_steps"] != 240:
        raise ValueError("incomplete developed window")
    history = run["history"]
    scale = 0.5 * case.rho0 * case.inlet_u_mean() ** 2 * case.cylinder_d
    changed = {"body_drag_fit", "body_lift_fit"}
    result = dict(
        interval_s=[history["t"][0], history["t"][-1]],
        steps=240,
        coefficient_scale_N_per_m=scale,
    )
    with np.load(
        archive / "exposed-tip-developed-sides.npz", allow_pickle=False
    ) as reference:
        for key in sorted(set(reference.files) - changed):
            np.testing.assert_array_equal(
                reference[key][:240], history[key], err_msg=key
            )
        result["identical_channels"] = sorted(set(reference.files) - changed)
        for direction in ("drag", "lift"):
            key = "body_" + direction + "_fit"
            control = reference[key][:240]
            adaptive = np.asarray(history[key])
            viscous = np.asarray(history[direction + "_viscous"])
            values = {}
            for label, force in (("linear", control), ("quadratic_affine", adaptive)):
                coefficient = (force + viscous) / scale
                values[label] = dict(
                    mean=float(coefficient.mean()),
                    half_range=float(np.ptp(coefficient) / 2),
                )
            values["rms_force_difference_N_per_m"] = float(
                np.sqrt(np.mean((adaptive - control) ** 2))
            )
            result[direction] = values
    if amplification_limit is not None:
        result["amplification_limit"] = amplification_limit
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--amplification-limit", type=float)
    args = parser.parse_args()
    print(json.dumps(measure(args.archive, args.amplification_limit), indent=2, allow_nan=False))
