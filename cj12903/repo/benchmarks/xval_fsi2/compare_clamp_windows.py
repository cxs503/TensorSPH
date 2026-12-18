"""Verify matched reflected-outlet FSI2 runs and compare clamp-dependent tip motion."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from audit_canonical_window import audit_window
from run_similarity_corrected import build_case, window_stats
from tensorsph.fsi2_modal import _mass_normalized_stiffness


def observe(metadata, trajectory, half_cell, window=(30, 50)):
    meta = json.loads(metadata.read_text())
    run, case = meta["run"], meta["case"]
    if case.get("half_cell_clamp", False) != half_cell or not run["reflected_outlet"]:
        raise ValueError("expected the specified clamp and reflected outlet")
    with np.load(trajectory, allow_pickle=False) as hist:
        # The original full-cell 45 s archive reported the longer 25–45 s
        # window. Verify its stored amplitudes before taking the matched slice.
        if window == (70, 90) and not half_cell and meta["window"]["t_start"] == 25.:
            original = window_stats(hist, 25.)
            for axis in ("x", "y"):
                key = f"tip_{axis}_amplitude"
                if not math.isclose(original[key], meta["window"][key], abs_tol=1e-13):
                    raise ValueError("original 25–45 s amplitude disagrees with trajectory")
            meta = dict(meta, window=window_stats(hist, 35.))
        checked = audit_window(meta, hist, *window)
        time = hist["t"].copy()
        disp = np.column_stack((hist["tip_x"],hist["tip_y"]))
        mask = time >= meta["window"]["t_start"]
        amplitude = .5*np.ptp(disp[mask],axis=0)
        for value, axis in zip(amplitude, ("x","y")):
            if not math.isclose(value, meta["window"][f"tip_{axis}_amplitude"],abs_tol=1e-13):
                raise ValueError("reported amplitude disagrees with trajectory")
    periodicity = checked["gate"]["periodicity"]
    result = dict(amplitudes_m=amplitude.tolist(), mean_m=disp[mask].mean(axis=0).tolist(),
                  samples=int(mask.sum()), accepted_steps=len(time), period_s=periodicity["period_s"],
                  cycles=periodicity["periods_in_window"], half_window_amplitude_ratio=periodicity["amplitude_ratio_second_over_first_half"],
                  vertical_frequency=checked["frequency"]["tip_y"], gate=checked["gate"]["status"], reasons=checked["gate"].get("reasons",[]),
                  particle_balance=checked["particle_balance"], coupling=checked["coupling"],
                  start_s=float(time[mask][0]), end_s=float(time[-1]))
    if "rod_substeps_per_fluid_step" in case:
        result["rod_substeps"] = case["rod_substeps_per_fluid_step"]
    else:
        # The archived full-cell run used the free Hessian divided by the
        # interior nodal mass in its stability controller.
        rod = build_case(case["dx"],case["u_mean"],case["c0"],case["rho_s_over_rho_f"])
        normalized, mass = _mass_normalized_stiffness(rod)
        uniform_mass = normalized*np.sqrt(np.outer(mass,mass))/mass[0]
        omega = math.sqrt(np.linalg.eigvalsh(uniform_mass)[-1])
        result["rod_substeps"] = max(1, math.ceil(case["dt"]*omega/rod.rod_stability_target-1e-12))
    physical = {k:v for k,v in case.items() if k not in (
        "half_cell_clamp","rod_substeps_per_fluid_step","rod_omega_max_rad_s","n_fluid")}
    controls = dict(case=physical, groups=meta["benchmark_groups"], reference_amplitudes_m=meta["reference"],
                    solver=run["solver"], max_iter=run["max_iter"], tol=run["tol"],
                    reflected_outlet=run["reflected_outlet"])
    for k in ("rotating_beam_faces","use_beam_pair_load","reconstruct_channel_shear","fluid_wall_friction",
              "lattice_beam_support","lattice_cylinder_support","iterate_wall_velocity"):
        controls[k] = run[k]
    return controls, result, time, disp


def verify_prefix(previous, extended):
    with np.load(previous, allow_pickle=False) as old, np.load(extended, allow_pickle=False) as new:
        if len(new["t"]) <= len(old["t"]) or not set(old.files).issubset(new.files):
            raise ValueError("expected a complete extension of the earlier history")
        for key in old.files:
            if not np.array_equal(old[key], new[key][:len(old[key])], equal_nan=True):
                raise ValueError(f"restart changed archived samples in {key}")


def compare(directory, *, late_window=False, window_end=None):
    if window_end is not None and (late_window or window_end not in (25, 35, 45)):
        raise ValueError("select a single archived window ending at 25, 35 or 45 s")
    end = window_end if window_end is not None else (35 if late_window else 25)
    window = (2*(end-10), 2*end)
    prefixes = ("reflected-outlet-dx002", "reflected-half-clamp-dx002")
    if end > 25:
        for prefix in prefixes:
            verify_prefix(directory/f"{prefix}-{end-10}s.npz", directory/f"{prefix}-{end}s.npz")
    full, half = [observe(directory/f"{prefix}-{end}s.json", directory/f"{prefix}-{end}s.npz", mode, window)
                  for prefix, mode in zip(prefixes, (False, True))]
    if full[0] != half[0] or not np.array_equal(full[2],half[2]):
        raise ValueError("different physical settings, discretization or accepted times")
    if full[1]["rod_substeps"] != half[1]["rod_substeps"]:
        raise ValueError("structural substep counts differ")
    mask = full[2] >= full[1]["start_s"]
    rms = np.sqrt(np.mean((full[3][mask]-half[3][mask])**2,axis=0))
    return dict(controls=full[0], full_cell=full[1], half_cell=half[1], sampled_tip_difference_rms_m=rms.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--window-end", type=int, choices=(25, 35, 45), help="end of a ten-second measurement window")
    selection.add_argument("--late-window", action="store_true", help="verify the 25 s restart prefixes and compare 25–35 s")
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, late_window=args.late_window, window_end=args.window_end),indent=2,allow_nan=False))
