"""Run the Turek–Hron FSI2 similarity-scaled case and score an admitted tip window.

The published transverse oscillation has St = f D/U = 0.2. The dry rod
frequency is reported independently. See docs/xval_fsi2/FSI2_REFERENCE_CORRECTION.md
for material inputs, amplitude references, and controls for historical runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from verdict_body_force_transient import periods_in_window, viv_period_band, BLOWUP_MACH_LIMIT, TIP_EXCURSION_LIMIT
from tensorsph.fsi2_parameter_gate import MIN_CYCLES_AMPLITUDE
from tensorsph.fsi2_reference import (BENCHMARK_FLUID, BENCHMARK_TIP, BENCHMARK_TIP_FREQUENCIES_HZ,
                                     compare_to_benchmark, summarise_body_forces, upcrossing_times)
from tensorsph.fsi2_similarity import (  # noqa: E402
    BENCHMARK_FSI2, similarity_corrected_case, similarity_report,
)
from tensorsph.fsi2_strong_coupling import run_fsi2_strong  # noqa: E402
from tensorsph.fsi2_turek_hron import beam_max_frequency, initial_state  # noqa: E402


def build_case(dx: float, u_mean: float, c0: float, ratio: float, ae: float | None = None, ramp_time: float | None = None):
    """Similarity-corrected case at the requested discretisation.

    ``ratio`` is left at the benchmark value (10.0) by default; other values vary the density ratio at fixed normalized stiffness.
    The full SPHinXsys case is configured by run_oss_matched.py.
    """
    case = similarity_corrected_case(U_mean=u_mean, Ae=ae)
    if ramp_time is not None:
        case.inlet_ramp_time = ramp_time
    case.dx = float(dx)
    case.sound_speed = float(c0)
    case.beam_rho = 1000.0 * float(ratio)
    case.n_beam_nodes = max(15, int(round(case.beam_length / float(dx))))
    case.max_rod_substeps = 4000
    case.rod_stability_target = 0.2
    return case


def beam_first_frequency(case) -> float:
    """Clamped-free beam first bending frequency ``1.8751^2/(2 pi) sqrt(EI/rhoA L^4)``.

    Only a scale for choosing the measurement window -- a geometry/material
    fact, not a fitted number.
    """
    t = case.beam_thickness
    inertia = t ** 3 / 12.0
    ei = case.beam_E * inertia
    rho_a = case.beam_rho * t
    return (1.8751 ** 2 / (2.0 * math.pi)) * math.sqrt(ei / (rho_a * case.beam_length ** 4))


def window_stats(series: dict, t_start: float) -> dict:
    """Half-range amplitudes and means over ``t >= t_start``."""
    t = np.asarray(series["t"], dtype=float)
    mask = t >= t_start
    n = int(mask.sum())
    if n < 2:
        return {"n_samples": n, "t_start": t_start,
                "tip_x_amplitude": 0.0, "tip_y_amplitude": 0.0,
                "tip_x_mean": float("nan"), "tip_y_mean": float("nan")}
    x = np.asarray(series["tip_x"], dtype=float)[mask]
    y = np.asarray(series["tip_y"], dtype=float)[mask]
    return {
        "n_samples": n,
        "t_start": t_start,
        "t_end": float(t[-1]),
        "tip_x_amplitude": float(0.5 * (x.max() - x.min())),
        "tip_y_amplitude": float(0.5 * (y.max() - y.min())),
        "tip_x_mean": float(x.mean()),
        "tip_y_mean": float(y.mean()),
        "tip_x_min": float(x.min()), "tip_x_max": float(x.max()),
        "tip_y_min": float(y.min()), "tip_y_max": float(y.max()),
    }


def first_tip_wall_exit(hist, case):
    """First accepted beam-tip centreline position outside the physical channel."""
    y = case.cylinder_y + np.asarray(hist["tip_y"], dtype=float)
    outside = np.flatnonzero((y < 0.) | (y > case.channel_height))
    if len(outside):
        i = int(outside[0])
        return {"time_s": float(hist["t"][i]), "tip_height_m": float(y[i]),
                "wall": "bottom" if y[i] < 0. else "top"}
    return None


def beam_wall_history(hist):
    """Summarise measured beam-face clearance, retaining coverage of legacy restarts."""
    if "beam_bottom_clearance_m" not in hist and "beam_top_clearance_m" not in hist:
        return None
    times = np.asarray(hist["t"])
    clearances = np.column_stack([hist["beam_bottom_clearance_m"], hist["beam_top_clearance_m"]])
    if clearances.shape != (len(times), 2):
        raise ValueError("beam clearances must span the accepted times")
    available = np.isfinite(clearances).all(axis=1)
    exits = np.flatnonzero(available & (clearances.min(axis=1) < 0.))
    event = None
    if len(exits):
        i = int(exits[0])
        side = int(np.argmin(clearances[i]))
        event = dict(time_s=float(times[i]), wall=("bottom", "top")[side],
                     clearance_m=float(clearances[i, side]))
    return dict(samples=int(available.sum()), total_samples=len(times), first_observed_exit=event)


def tip_comparison(hist, stats, case, similarity, aborted):
    """Qualify the actual tip window before computing its reference errors."""
    t = np.asarray(hist["t"], dtype=float)
    first = int(np.searchsorted(t, stats["t_start"]))
    band = viv_period_band(case.inlet_u_max * 2 / 3, case.cylinder_d)
    cycles = periods_in_window(t, hist["tip_y"], first, band)
    reasons = []
    if not similarity["passed"]:
        reasons.append("dimensionless groups differ from the tip reference")
    if aborted:
        reasons.append("coupled integration aborted")
    if not cycles["amplitude_stationary"] or not cycles["period_in_band"]:
        reasons.append("tip window lacks a stationary oscillation in the VIV band")
    if (cycles["periods_in_window"] or 0) < MIN_CYCLES_AMPLITUDE:
        reasons.append("fewer than three measured cycles in the window")
    for field, limit in (("max_speed", case.sound_speed * BLOWUP_MACH_LIMIT),
                         ("tip_x", case.beam_length * TIP_EXCURSION_LIMIT),
                         ("tip_y", case.beam_length * TIP_EXCURSION_LIMIT)):
        values = np.asarray(hist[field], dtype=float)[first:]
        if not np.all(np.isfinite(values) & (np.abs(values) <= limit)):
            reasons.append(f"{field} outside finite physical range")
    exit_event = first_tip_wall_exit(hist, case)
    wall_history = beam_wall_history(hist)
    wall_fields = {"beam_wall_history": wall_history} if wall_history is not None else {}
    if wall_history is not None:
        if wall_history["first_observed_exit"]:
            reasons.append("beam surface left the channel during integration")
        if wall_history["samples"] != len(t):
            reasons.append("beam surface clearance has incomplete coverage")
    if exit_event:
        reasons.append("beam-tip centreline left the channel during integration")
    if reasons:
        return {**wall_fields, "first_tip_wall_exit": exit_event, "status": "withheld", "reasons": reasons, "periodicity": cycles,
                "rows": [], "passed_15": False, "passed_3": False, "worst_rel_error": None}
    return {**wall_fields, **compare_to_benchmark(stats), "status": "scored", "periodicity": cycles}


def tip_frequency_window(hist, first, case, gate):
    """Score complete cycles only in a physically admitted, stationary window."""
    t = np.asarray(hist["t"], dtype=float)[first:]
    scale = (case.inlet_u_mean()/case.cylinder_d) / (BENCHMARK_FLUID["u_mean"]/BENCHMARK_FLUID["D"])
    result = {}
    for axis, frequency in BENCHMARK_TIP_FREQUENCIES_HZ.items():
        reference = frequency * scale
        row = {"reference_hz": reference, "complete_cycles": 0, "measured_hz": None,
               "relative_error": None, "status": "withheld"}
        result[axis] = row
        signal = np.asarray(hist[axis], dtype=float)[first:]
        if len(t) < 2 or not np.isfinite(signal).all():
            continue
        level = .5 * (float(signal.min()) + float(signal.max()))
        crossings = upcrossing_times(t, signal, level)
        cycles = max(0, len(crossings)-1)
        row.update(complete_cycles=cycles, crossing_level_m=level)
        if len(crossings):
            row.update(first_upcrossing_s=float(crossings[0]), last_upcrossing_s=float(crossings[-1]))
        if cycles:
            row["measured_hz"] = cycles / float(crossings[-1] - crossings[0])
        periodicity = periods_in_window(t, signal, 0)
        period = periodicity["period_s"]
        row["autocorrelation_frequency_hz"] = 1./period if period else None
        if gate["status"] == "scored" and cycles >= MIN_CYCLES_AMPLITUDE and periodicity["amplitude_stationary"]:
            row.update(status="scored", relative_error=row["measured_hz"]/reference - 1.)
    return result


def whole_body_force_window(hist, mask, case):
    """Combine cylinder and beam pressure and viscous loads before taking extrema."""
    channels = ("body_drag_fit", "body_lift_fit", "drag_viscous", "lift_viscous")
    if not mask.any():
        return {"n_samples": 0, "reason": "empty measurement window"}
    if any(len(hist.get(k, [])) != len(mask) for k in channels):
        return {"n_samples": 0, "reason": "whole-body force history missing"}
    px, py, vx, vy = (np.asarray(hist[k], dtype=float)[mask] for k in channels)
    if not np.isfinite([px, py, vx, vy]).all():
        return {"n_samples": 0, "reason": "incomplete whole-body force window"}
    return summarise_body_forces(px + vx, py + vy, case.rho0, case.inlet_u_mean(), case.cylinder_d)


def beam_mode_window(history, first):
    """Partition measured transverse tip variance among two bending modes and the remainder."""
    t = np.asarray(history["t"], dtype=float)
    keys = ("tip_y", "tip_y_mode_1_m", "tip_y_mode_2_m")
    if len(t) - first < 2 or any(len(history.get(k, [])) != len(t) for k in keys):
        return {"n_samples": 0, "reason": "missing transverse mode window"}
    total, mode1, mode2 = (np.asarray(history[k][first:], dtype=float) for k in keys)
    if not np.all(np.isfinite([total, mode1, mode2])):
        return {"n_samples": 0, "reason": "incomplete transverse mode window"}
    fluctuation = total - total.mean()
    variance = float(np.mean(fluctuation**2))
    result = {"n_samples": len(total), "start_s": float(t[first]), "end_s": float(t[-1]),
              "tip_variance_m2": variance}
    for name, y in (("mode_1", mode1), ("mode_2", mode2), ("remaining", total - mode1 - mode2)):
        centred = y - y.mean()
        result[name] = {"mean_m": float(y.mean()), "half_range_m": float(np.ptp(y)/2),
                        "rms_fluctuation_m": float(np.sqrt(np.mean(centred**2))),
                        "tip_variance_fraction": float(np.mean(centred * fluctuation) / variance)
                        if variance > 0 else None}
    work_keys = ("transverse_mode_1_work_J_m", "transverse_mode_2_work_J_m",
                 "transverse_load_work_J_m", "axial_load_work_J_m", "applied_nodal_work_J_m")
    if all(len(history.get(key, [])) == len(t) for key in work_keys):
        # Only complete increments between the first and last observed position.
        work = np.asarray([history[key][first+1:] for key in work_keys])
        if np.isfinite(work).all():
            w1, w2, transverse, axial, applied = work
            result["external_work"] = dict(n_steps=len(w1), mode_1_J_m=float(w1.sum()),
                mode_2_J_m=float(w2.sum()), other_transverse_J_m=float((transverse - w1 - w2).sum()),
                transverse_J_m=float(transverse.sum()), axial_J_m=float(axial.sum()),
                applied_J_m=float(applied.sum()), max_step_closure_J_m=float(np.max(abs(transverse + axial - applied))))
    return result


def coupling_window(history, first, beam_length):
    """Summarize accepted coupling decisions and scale the interface residual to metres."""
    times = np.asarray(history["t"], dtype=float)
    steps = len(times) - first
    if steps < 1:
        return {"n_samples": 0}
    result = {"n_samples": steps, "start_s": float(times[first]), "end_s": float(times[-1])}
    for key in ("coupling_iterations", "coupling_converged", "coupling_residual",
                "coupling_residual_abs", "aitken_omega"):
        channel = history.get(key, [])
        if len(channel) != len(times):
            continue
        values = np.asarray(channel[first:], dtype=float)
        if not np.isfinite(values).all():
            continue
        if key == "coupling_iterations":
            counts, frequency = np.unique(values.astype(int), return_counts=True)
            result["iteration_counts"] = dict(zip(map(str, counts), map(int, frequency)))
        elif key == "coupling_converged":
            result["unconverged_steps"] = int(np.count_nonzero(values == 0))
        elif key == "coupling_residual":
            result["max_relative_residual"] = float(values.max())
        elif key == "coupling_residual_abs":
            result["max_interface_residual_norm_m"] = float(values.max() * beam_length)
        else:
            result["aitken_omega_range"] = [float(values.min()), float(values.max())]
    return result


def particle_balance_window(history, first):
    """Count fluxes over complete steps bracketed by observed particle counts."""
    times = history["t"][first:]
    if len(times) < 2:
        return {"n_steps": 0}
    counts = np.asarray(history["n_fluid"][first:])
    if not np.isfinite(counts).all():
        return {"n_steps": 0, "reason": "missing fluid particle counts"}
    result = dict(n_steps=len(counts)-1, start_s=float(times[0]), end_s=float(times[-1]),
                  initial_particles=int(counts[0]), final_particles=int(counts[-1]),
                  minimum_particles=int(counts.min()), maximum_particles=int(counts.max()),
                  count_change=int(counts[-1]-counts[0]))
    for key in ("injected", "removed"):
        if len(history.get(key, ())) != len(history["t"]):
            return result
    injected = np.asarray(history["injected"][first+1:])
    removed = np.asarray(history["removed"][first+1:])
    if np.isfinite(injected).all() and np.isfinite(removed).all():
        defect = np.diff(counts) - injected + removed
        result.update(injected=int(injected.sum()), removed=int(removed.sum()),
                      maximum_step_count_defect=int(np.max(np.abs(defect))))
    return result


def interface_work_window(history, first):
    """Sum complete accepted steps between the first and last tip samples."""
    times = history["t"]
    if len(times) - first < 2:
        return {"n_steps": 0}
    fields = ("face_virtual_work_J_m", "wall_traction_work_J_m",
              "raw_nodal_work_J_m", "applied_nodal_work_J_m")
    if any(len(history.get(key, [])) != len(times) for key in fields):
        return {"n_steps": 0, "reason": "missing interface work history"}
    work = np.array([history[key][first+1:] for key in fields])
    if not np.isfinite(work).all():
        return {"n_steps": 0, "reason": "incomplete interface work window"}
    face, wall, raw, applied = work
    result = {
        "n_steps": len(face), "start_s": times[first], "end_s": times[-1],
        **dict(zip(fields, work.sum(axis=1).tolist())),
        "max_transfer_error_J_m": float(np.max(np.abs(raw-face))),
        "wall_motion_difference_J_m": float((face-wall).sum()),
        "load_relaxation_difference_J_m": float((applied-raw).sum()),
        "absolute_step_work_difference_J_m": float(np.abs(applied-wall).sum()),
    }
    if "beam_pair_work_J_m" in history:
        values = np.asarray(history["beam_pair_work_J_m"])[first+1:]
        if len(values) == len(applied) and np.isfinite(values).all():
            result["beam_pair_work_J_m"] = float(values.sum())
            result["applied_minus_pair_work_J_m"] = float((applied-values).sum())
            result["absolute_applied_minus_pair_work_J_m"] = float(np.abs(applied-values).sum())
    for channel, output, reduce in (
        ("beam_pair_abs_site_work_J_m", "absolute_site_work_J_m", np.sum),
        ("beam_pair_sum_force_norms_N_m", "peak_sum_pair_force_norms_N_m", np.max),
    ):
        values = np.asarray(history.get(channel, []))[first+1:]
        if len(values) == len(applied) and np.isfinite(values).all():
            result[output] = float(reduce(values))
    return result


def dominant_frequency(t: np.ndarray, y: np.ndarray) -> float:
    """Largest non-DC FFT peak of a detrended series (Hz); NaN if degenerate."""
    if t.size < 8:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    if not math.isfinite(dt) or dt <= 0.0:
        return float("nan")
    sig = y - y.mean()
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freqs = np.fft.rfftfreq(sig.size, d=dt)
    if spec.size < 3:
        return float("nan")
    k = int(np.argmax(spec[1:]) + 1)
    return float(freqs[k])


STATE_FIELDS = ("beam_nodes", "beam_vel", "fluid_pos", "fluid_vel",
                "fluid_mass", "load", "inflow_deficit_rows")


def save_checkpoint(path: Path, state, hist: dict, meta: dict) -> None:
    """Persist everything a restart needs (geometry is rebuilt from the case)."""
    blob = {k: getattr(state, k) for k in STATE_FIELDS if getattr(state, k) is not None}
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({
            "tensors": {k: v.detach().cpu() for k, v in blob.items()},
            "aitken_omega": state.aitken_omega,
            "time": float(state.time),
            "inflow_deficit": float(state.inflow_deficit),
            "history": {k: list(v) for k, v in hist.items()},
            "meta": meta,
        }, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, state):
    """Restore a checkpoint into ``state``; returns (history, meta)."""
    blob = torch.load(path, weights_only=False)
    state.aitken_omega = blob.get("aitken_omega")
    if "aitken_omega" not in blob and blob.get("meta", {}).get("solver") == "aitken":
        warnings.warn("Legacy checkpoint lacks Aitken relaxation factor; resuming with its initial value.", RuntimeWarning)
    for k, v in blob["tensors"].items():
        cur = getattr(state, k)
        if cur is None:
            setattr(state, k, torch.as_tensor(v, device=state.fluid_pos.device))
        else:
            setattr(state, k, torch.as_tensor(v, dtype=cur.dtype, device=cur.device))
    state.time = float(blob["time"])
    state.inflow_deficit = float(blob.get("inflow_deficit", 0.0))
    if "inflow_deficit" not in blob and state.time > 0:
        warnings.warn("Legacy checkpoint omitted inlet particle accumulators. "
                      "Resumed inlet flux can differ from a continuous run.", RuntimeWarning)
    return blob["history"], blob.get("meta", {})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cylinder-pressure-amplification-limit", type=float,
                    help="maximum pressure perturbation gain for the quadratic cylinder observer")
    ap.add_argument("--cylinder-load-arm", choices=("fit", "avg", "quadratic_affine"), default="fit",
                    help="pressure reconstruction for the reported cylinder force")
    ap.add_argument("--beam-pressure-amplification-limit", type=float,
                    help="upper bound on affine wall-pressure sensitivity to neighbour perturbations")
    ap.add_argument("--affine-beam-pressure", action="store_true",
                    help="fit an affine pressure field to the selected beam-side neighbours")
    ap.add_argument("--fluid-side-beam-pressure", action="store_true",
                    help="sample beam pressure only on the fluid side of each moving face")
    ap.add_argument("--exposed-tip-pressure", action="store_true",
                    help="integrate the fluid-side pressure on the exposed beam end")
    ap.add_argument("--deformed-face-pressure", action="store_true",
                    help="integrate linearly interpolated pressures on current upper and lower face segments")
    ap.add_argument("--trapezoidal-beam-traction", action="store_true",
                    help="use half tributary lengths at both ends of each beam face")
    ap.add_argument("--half-cell-clamp", action="store_true", help="integrate the wall-to-first-tangent rotation over half a segment")
    ap.add_argument("--beam-modes", action="store_true", help="record first and second dry bending-mode contributions to tip y")
    ap.add_argument("--dx", type=float, default=0.02)
    ap.add_argument("--t-end", type=float, default=25.0)
    ap.add_argument("--t-measure-start", type=float, default=None,
                    help="default: two published transverse periods at this speed after inlet ramp")
    ap.add_argument("--u-mean", type=float, default=0.2)
    ap.add_argument("--c0", type=float, default=5.0)
    ap.add_argument("--ramp-time", type=float, help="cosine inlet ramp in seconds (canonical default 2 / U_mean)")
    ap.add_argument("--ae", type=float, default=BENCHMARK_FSI2["Ae"], help="E / (rho_f U_mean squared)")
    ap.add_argument("--ratio", type=float, default=BENCHMARK_FSI2["rho_s_over_rho_f"],
                    help="rho_s/rho_f; 10 = FSI2 benchmark")
    ap.add_argument("--solver", default="iqn-ils")
    ap.add_argument("--reconstruct-channel-shear", action="store_true",
                    help="Centre fluid rows and extend tangential velocity into horizontal channel ghosts")
    ap.add_argument("--fluid-wall-friction", type=float, default=0.,
                    help="fluid-wall viscosity blend (0 to 1) in the WCSPH equations")
    ap.add_argument("--rotating-beam-faces", action="store_true",
                    help="Include face-offset rotation in surface velocities and load transfer")
    ap.add_argument("--use-beam-pair-load", action="store_true",
                    help="Drive the rod with actual WCSPH wall pair reactions")
    ap.add_argument("--measure-beam-pair-work", action="store_true",
                    help="record actual fluid pair reaction work at beam wall sites")
    ap.add_argument("--lattice-beam-support", action="store_true",
                    help="advect beam volume quadrature with the rod segments")
    ap.add_argument("--lattice-cylinder-support", action="store_true",
                    help="use excluded lattice sites for rigid-cylinder fluid quadrature")
    ap.add_argument("--reflected-outlet", action="store_true", help="use a zero-gradient fluid extension at the outlet")
    ap.add_argument("--iterate-wall-velocity", action="store_true",
                    help="use the interface iterate displacement divided by dt for the moving fluid wall")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts" / "xval_fsi2"))
    ap.add_argument("--ckpt", default="",
                    help="checkpoint file; written every --ckpt-every steps")
    ap.add_argument("--resume", action="store_true",
                    help="continue from --ckpt (same dx / c0 / ratio / solver required)")
    ap.add_argument("--ckpt-every", type=int, default=200)
    args = ap.parse_args()

    if args.ckpt_every < 1:
        ap.error("--ckpt-every must be positive")
    case = build_case(args.dx, args.u_mean, args.c0, args.ratio, args.ae, args.ramp_time)
    case.cylinder_load_arm = args.cylinder_load_arm
    cylinder_limit = args.cylinder_pressure_amplification_limit
    if cylinder_limit is not None and (case.cylinder_load_arm != "quadratic_affine"
                                       or not math.isfinite(cylinder_limit) or cylinder_limit < 1.):
        ap.error("a finite cylinder limit >= 1 requires --cylinder-load-arm quadratic_affine")
    case.cylinder_pressure_amplification_limit = cylinder_limit
    limit = args.beam_pressure_amplification_limit
    if limit is not None and (not args.affine_beam_pressure or not math.isfinite(limit) or limit < 1.):
        ap.error("a finite limit >= 1 requires --affine-beam-pressure")
    case.beam_pressure_amplification_limit = limit
    case.affine_beam_pressure = args.affine_beam_pressure
    case.fluid_side_beam_pressure = args.fluid_side_beam_pressure
    if args.exposed_tip_pressure and args.use_beam_pair_load:
        ap.error("--exposed-tip-pressure needs pressure-derived beam loads")
    case.exposed_tip_pressure = args.exposed_tip_pressure
    case.deformed_face_pressure = args.deformed_face_pressure
    case.trapezoidal_beam_traction = args.trapezoidal_beam_traction
    case.half_cell_clamp = args.half_cell_clamp
    case.reflected_outlet = args.reflected_outlet
    case.lattice_cylinder_support = args.lattice_cylinder_support
    case.lattice_beam_support = args.lattice_beam_support
    case.rotating_beam_faces = args.rotating_beam_faces
    case.use_beam_pair_load = args.use_beam_pair_load
    case.measure_beam_pair_work = args.measure_beam_pair_work
    case.reconstruct_channel_shear = args.reconstruct_channel_shear
    case.fluid_wall_friction = args.fluid_wall_friction
    sim = similarity_report(case)
    canonical_ramp = 2. / case.inlet_u_mean()
    sim["inlet_ramp"] = {"duration_s": case.inlet_ramp_time, "reference_s": canonical_ramp}
    if not math.isclose(case.inlet_ramp_time, canonical_ramp, rel_tol=1.e-12):
        sim["failed"].append("inlet_ramp_time")
        sim["passed"] = False
    AE_VALUE = next(g["value"] for g in sim["groups"] if g["name"] == "Ae")
    f1 = beam_first_frequency(case)
    period = 1.0 / f1
    ramp = float(case.inlet_ramp_time)
    t_start = args.t_measure_start
    if t_start is None:
        t_start = ramp + 2.0 * case.cylinder_d / (.2 * case.inlet_u_mean())
    dt = case.dt()
    n_steps = int(round(args.t_end / dt))
    tag = args.tag or f"dx{args.dx:g}_{args.solver}_ratio{args.ratio:g}"

    print(f"[setup] dx={args.dx} dt={dt:.6e} steps={n_steps} "
          f"n_beam_nodes={case.n_beam_nodes} f1={f1:.4f} Hz (T={period:.3f} s) "
          f"measure from t={t_start:.3f} s", flush=True)
    print(f"[similarity] passed={sim['passed']} groups={json.dumps(sim['groups'])}",
          flush=True)

    state = initial_state(case)
    hist: dict = {k: [] for k in ("t", "tip_x", "tip_y", "drag", "lift",
                                  "max_speed", "n_fluid", "coupling_iterations",
                                  "coupling_residual", "coupling_converged")}
    ckpt = Path(args.ckpt) if args.ckpt else None
    meta = {"dx": args.dx, "c0": args.c0, "ratio": args.ratio, "ae": args.ae, "ramp_time": ramp,
            "half_cell_clamp": case.half_cell_clamp,
            "cylinder_load_arm": case.cylinder_load_arm,
            "cylinder_pressure_amplification_limit": cylinder_limit,
            **({"beam_pressure_amplification_limit": limit} if limit is not None else {}),
            **({"affine_beam_pressure": True} if case.affine_beam_pressure else {}),
            **({"fluid_side_beam_pressure": True} if case.fluid_side_beam_pressure else {}),
            "deformed_face_pressure": case.deformed_face_pressure,
            "exposed_tip_pressure": case.exposed_tip_pressure,
            "trapezoidal_beam_traction": case.trapezoidal_beam_traction,
            "rotating_beam_faces": args.rotating_beam_faces,
            "use_beam_pair_load": args.use_beam_pair_load,
            "reconstruct_channel_shear": args.reconstruct_channel_shear,
            "fluid_wall_friction": args.fluid_wall_friction, "lattice_beam_support": args.lattice_beam_support, "lattice_cylinder_support": args.lattice_cylinder_support, "reflected_outlet": args.reflected_outlet, "iterate_wall_velocity": args.iterate_wall_velocity,
            "solver": args.solver, "u_mean": args.u_mean, "max_iter": args.max_iter, "tol": args.tol}
    if args.reconstruct_channel_shear:
        meta["channel_row_layout"] = "centred"
    if args.resume:
        if ckpt is None or not ckpt.exists():
            raise SystemExit("--resume needs an existing --ckpt")
        hist, prev = load_checkpoint(ckpt, state)
        # Older driver checkpoints always used the former fixed stiffness.
        prev.setdefault("ae", 5600.)
        prev.setdefault("ramp_time", 1.)
        prev.setdefault("iterate_wall_velocity", False)
        prev.setdefault("reflected_outlet", False)
        prev.setdefault("lattice_cylinder_support", False)
        prev.setdefault("lattice_beam_support", False)
        if prev.get("reconstruct_channel_shear"):
            prev.setdefault("channel_row_layout", "uncentred")
        prev.setdefault("reconstruct_channel_shear", False)
        prev.setdefault("fluid_wall_friction", 0.)
        prev.setdefault("use_beam_pair_load", False)
        prev.setdefault("rotating_beam_faces", False)
        prev.setdefault("half_cell_clamp", False)
        prev.setdefault("cylinder_load_arm", "fit")
        prev.setdefault("cylinder_pressure_amplification_limit", None)
        if prev.get("beam_pressure_amplification_limit") != limit:
            raise SystemExit("checkpoint/case mismatch on beam_pressure_amplification_limit")
        if prev.get("affine_beam_pressure", False) != case.affine_beam_pressure:
            raise SystemExit("checkpoint/case mismatch on affine_beam_pressure")
        if prev.get("fluid_side_beam_pressure", False) != case.fluid_side_beam_pressure:
            raise SystemExit("checkpoint/case mismatch on fluid_side_beam_pressure")
        prev.setdefault("exposed_tip_pressure", False)
        if prev.get("deformed_face_pressure", False) != case.deformed_face_pressure:
            raise SystemExit("checkpoint/case mismatch on deformed_face_pressure")
        prev.setdefault("trapezoidal_beam_traction", False)
        bad = [k for k in meta if prev.get(k, meta[k]) != meta[k]]
        if bad:
            raise SystemExit(f"checkpoint/case mismatch on {bad}")
        print(f"[resume] t={state.time:.4f} s, {len(hist['t'])} samples", flush=True)

    weights = None
    if args.beam_modes:
        from tensorsph.fsi2_modal import transverse_tip_projection
        frequencies, weights = transverse_tip_projection(case)
    t0 = time.time()
    restored_steps = len(hist["t"])
    done = restored_steps
    if done > n_steps:
        ap.error("checkpoint already extends past the requested end time")
    aborted = False
    while done < n_steps:
        n = min(args.ckpt_every, n_steps - done)
        state, chunk = run_fsi2_strong(
            case, n, interface_solver=args.solver,
            max_iter=args.max_iter, tol=args.tol, state=state, stop_on_abort=True, tip_mode_weights=weights,
            wall_velocity_from_iterate=args.iterate_wall_velocity)
        for k in hist.keys() - chunk["history"].keys():
            hist[k].extend([float("nan")] * int(chunk["n_steps"]))
        for k in chunk["history"]:
            if k not in hist:
                hist[k] = [float("nan")] * done
            hist[k].extend(chunk["history"][k])
        done += int(chunk["n_steps"])
        aborted = bool(chunk["aborted"])
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(ckpt, state, hist, meta)
        print(f"  [chunk] done={done}/{n_steps} t={state.time:.4f}s "
              f"elapsed={time.time() - t0:.0f}s", flush=True)
        if aborted:
            break
    wall = time.time() - t0
    result = {"aborted": aborted}

    for k in ("t", "tip_x", "tip_y", "drag", "lift", "max_speed", "n_fluid",
              "coupling_iterations", "coupling_residual", "coupling_converged"):
        hist.setdefault(k, [])
    t = np.asarray(hist["t"], dtype=float)
    finite = bool(np.all(np.isfinite(np.asarray(hist["tip_x"], dtype=float))) and
                  np.all(np.isfinite(np.asarray(hist["tip_y"], dtype=float))))
    stats = window_stats(hist, t_start)
    gate = tip_comparison(hist, stats, case, sim, aborted)

    # Legacy beam pressure force statistics (N/m).
    mask = t >= t_start
    drag = np.asarray(hist["drag"], dtype=float)[mask] if mask.any() else np.array([])
    lift = np.asarray(hist["lift"], dtype=float)[mask] if mask.any() else np.array([])
    forces = {
        "n_samples": int(drag.size),
        "drag_mean": float(drag.mean()) if drag.size else float("nan"),
        "drag_amplitude": float(0.5 * (drag.max() - drag.min())) if drag.size else float("nan"),
        "lift_mean": float(lift.mean()) if lift.size else float("nan"),
        "lift_amplitude": float(0.5 * (lift.max() - lift.min())) if lift.size else float("nan"),
    }
    f_tip = dominant_frequency(t[mask], np.asarray(hist["tip_y"], dtype=float)[mask]) \
        if mask.sum() > 8 else float("nan")
    iters = np.asarray(hist["coupling_iterations"], dtype=float)
    payload = {
        "anchor": "XVAL-SPH-FSI2-BENCHMARK-AND-FORCE-FROM-FLUID",
        "tag": tag,
        "decision": ("Beam-tip amplitude of the similarity-corrected FSI2 case vs "
                     "Turek-Hron FSI2 within the owner 15 % standard"),
        "reference": dict(BENCHMARK_TIP),
        "benchmark_groups": dict(BENCHMARK_FSI2),
        "similarity": {k: v for k, v in sim.items() if k != "case"},
        "case": {
            "dx": args.dx, "dt": dt, "c0": args.c0, "u_mean": args.u_mean,
            "u_max_inlet": case.inlet_u_max, "viscosity": case.viscosity,
            "Re": case.reynolds(), "Ae": float(AE_VALUE),
            "beam_E": case.beam_E, "beam_rho": case.beam_rho,
            "beam_length": case.beam_length, "beam_thickness": case.beam_thickness,
            "rho_s_over_rho_f": args.ratio,
            "half_cell_clamp": case.half_cell_clamp,
            "cylinder_load_arm": case.cylinder_load_arm,
            "cylinder_pressure_amplification_limit": cylinder_limit,
            **({"beam_pressure_amplification_limit": limit} if limit is not None else {}),
            **({"affine_beam_pressure": True} if case.affine_beam_pressure else {}),
            **({"fluid_side_beam_pressure": True} if case.fluid_side_beam_pressure else {}),
            "deformed_face_pressure": case.deformed_face_pressure,
            "exposed_tip_pressure": case.exposed_tip_pressure,
            "trapezoidal_beam_traction": case.trapezoidal_beam_traction,
            "rod_omega_max_rad_s": beam_max_frequency(case),
            "rod_substeps_per_fluid_step": case.rod_substeps_effective(),
            "n_beam_nodes": case.n_beam_nodes, "n_fluid": int(state.fluid_pos.shape[0]),
            "ramp_time": ramp, "beam_f1_hz": f1, "beam_period_s": period,
        },
        "run": {
            "solver": args.solver, "max_iter": args.max_iter, "tol": args.tol,
            "rotating_beam_faces": args.rotating_beam_faces,
            "use_beam_pair_load": args.use_beam_pair_load,
            "reconstruct_channel_shear": args.reconstruct_channel_shear,
            "fluid_wall_friction": args.fluid_wall_friction, "lattice_beam_support": args.lattice_beam_support, "lattice_cylinder_support": args.lattice_cylinder_support, "reflected_outlet": args.reflected_outlet, "iterate_wall_velocity": args.iterate_wall_velocity,
            "requested_steps": n_steps, "completed_steps": int(t.size),
            "t_end_requested": args.t_end,
            "t_end_actual": float(t[-1]) if t.size else 0.0,
            "aborted": bool(result["aborted"]), "finite": finite,
            "wall_clock_s": round(wall, 2),
            "restored_steps": restored_steps,
            "s_per_step": round(wall / (done - restored_steps), 4) if done > restored_steps else None,
            "mean_coupling_iterations": float(iters.mean()) if iters.size else float("nan"),
            "max_coupling_iterations": float(iters.max()) if iters.size else float("nan"),
        },
        "window": stats,
        "gate": gate,
        "tip_frequency_window": tip_frequency_window(hist, int(np.searchsorted(t, t_start)), case, gate),
        "forces": forces,
        "whole_body_forces": whole_body_force_window(hist, mask, case),
        "coupling_window": coupling_window(hist, int(np.searchsorted(t, t_start)), case.beam_length),
        "particle_balance": particle_balance_window(hist, int(np.searchsorted(t, t_start))),
        "interface_work": interface_work_window(hist, int(np.searchsorted(t, t_start))),
        "tip_y_dominant_frequency_hz": f_tip,
        "tip_y_dominant_strouhal": (f_tip * case.cylinder_d / (args.u_mean * 1.0)
                                    if math.isfinite(f_tip) else float("nan")),
    }

    if weights is not None:
        payload["dry_bending_frequencies_hz"] = frequencies.tolist()
        payload["beam_mode_window"] = beam_mode_window(hist, int(np.searchsorted(t, t_start)))
    os.makedirs(args.out_dir, exist_ok=True)
    base = Path(args.out_dir) / f"similarity_corrected_{tag}"
    with open(base.parent / (base.name + ".json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    with open(base.parent / (base.name + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "tip_x", "tip_y", "drag", "lift", "max_speed",
                    "coupling_iterations", "coupling_residual"])
        for i in range(t.size):
            w.writerow([hist["t"][i], hist["tip_x"][i], hist["tip_y"][i],
                        hist["drag"][i], hist["lift"][i], hist["max_speed"][i],
                        hist["coupling_iterations"][i], hist["coupling_residual"][i]])
    np.savez_compressed(
        base.parent / (base.name + ".npz"),
        **{k: np.asarray(v, dtype=float) for k, v in hist.items()})

    print(json.dumps({k: payload[k] for k in
                      ("run", "window", "forces", "tip_y_dominant_frequency_hz")},
                     indent=2), flush=True)
    for row in gate["rows"]:
        print(f"  {row['quantity']:18s} ref={row['reference']:.6g} "
              f"got={row['computed']:.6g} rel={row['rel_error']*100:+.2f}% "
              f"pass15={row['pass_15']} pass3={row['pass_3']}", flush=True)
    print(f"wrote {base}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())