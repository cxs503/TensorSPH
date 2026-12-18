"""Compare two beam traction quadratures on a common 35–45 s FSI2 window."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_clamp_windows import observe
from compare_pressure_fit_restart import measure as compare_pressure_fit
from run_similarity_corrected import build_case, interface_work_window, whole_body_force_window
from tensorsph.fsi2_reference import compare_body_forces


def measure(assets):
    prefix = assets / "beam-traction-window"
    with np.load(assets/"reflected-half-clamp-dx002-35s.npz", allow_pickle=False) as checkpoint:
        restart_step = len(checkpoint["t"])
        restart_time = float(checkpoint["t"][-1])
    source = json.loads((Path(__file__).parent/"reference/canonical/sources.json").read_text())
    drag, amplitude = source["source_drag_mean_and_half_range_N_m"]
    reference = dict(drag_mean=drag/50., drag_amplitude=amplitude/50.,
                     lift_amplitude=source["source_lift_mean_and_half_range_N_m"][1]/50.)
    observations = {}
    runs = []
    for arm in ("uniform", "trapezoidal"):
        path = prefix/f"{arm}.npz"
        metadata = prefix/f"{arm}.json"
        controls, tip, t, displacement = observe(metadata, path, True, (70, 90))
        case = controls["case"].copy()
        if case.pop("trapezoidal_beam_traction") != (arm == "trapezoidal"):
            raise ValueError("wrong traction quadrature")
        controls["case"] = case
        runs.append((controls, t, displacement))
        model = build_case(case["dx"], case["u_mean"], case["c0"], case["rho_s_over_rho_f"],
                           case["Ae"], case["ramp_time"])
        with np.load(path, allow_pickle=False) as history:
            with np.load(assets/"beam-traction-startup"/f"similarity_corrected_{arm}.npz",
                         allow_pickle=False) as startup:
                for field in ("t", "tip_x", "tip_y", "drag", "lift", "raw_nodal_work_J_m", "face_virtual_work_J_m"):
                    np.testing.assert_array_equal(history[field][:len(startup["t"])], startup[field])
            if arm == "uniform":
                with np.load(assets/"reflected-half-clamp-dx002-45s.npz", allow_pickle=False) as old:
                    for field in ("t", "tip_x", "tip_y", "drag", "lift", "n_fluid"):
                        np.testing.assert_array_equal(history[field], old[field])
                    scale = .5*model.rho0*model.inlet_u_mean()**2*model.cylinder_d
                    earlier = json.loads((assets/"plane-restart-comparison.json").read_text())["half"]
                    if compare_pressure_fit(old, history, scale) != earlier:
                        raise ValueError("initial cylinder pressure replay changed")
                    cylinder_effect = compare_pressure_fit(old, history, scale, end=45.)
            if t[restart_step-1] != restart_time or not 35 <= restart_time < 35+case["dt"]:
                raise ValueError("unexpected restart boundary")
            mask = t > restart_time
            whole = whole_body_force_window(history, mask, model)
            work = interface_work_window(history, restart_step-1)
            count = int(mask.sum())
            if count != whole["n_samples"] or count != work["n_steps"] or count+1 != tip["samples"]:
                raise ValueError("force and work must cover all newly integrated steps")
            fit = compare_body_forces(whole)
            for row in fit["rows"]:
                np.testing.assert_allclose(row["reference"], reference[row["quantity"]], rtol=1e-12)
        observations[arm] = dict(tip=tip, whole_body=whole, interface_work=work, force_comparison=fit,
                                 force_start_s=float(t[restart_step]))
    (left, t, baseline), (right, times, study) = runs
    if left != right:
        raise ValueError("unmatched physical or numerical controls")
    np.testing.assert_array_equal(t, times)
    mask = t >= 35.
    return dict(published_reference=source["sources"]["published_table"], controls=left,
                restart_time_s=restart_time, arms=observations, uniform_cylinder_fit_effect=cylinder_effect,
                sampled_tip_difference_rms_m=np.sqrt(np.mean((baseline[mask]-study[mask])**2,axis=0)).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(args.assets)
    if args.check_against and result != json.loads(args.check_against.read_text()):
        raise ValueError("paired benchmark differs from archive")
    print(json.dumps(result, indent=2, allow_nan=False))
