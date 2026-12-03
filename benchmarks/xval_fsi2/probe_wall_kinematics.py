"""Advance both moving-wall formulas from one saved FSI2 state and compare traction work."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import (
    build_case, coupling_window, first_tip_wall_exit, interface_work_window, load_checkpoint, particle_balance_window,
)
from tensorsph.fsi2_strong_coupling import run_fsi2_strong
from tensorsph.fsi2_turek_hron import initial_state


def probe(path, steps, vary="iterate_wall_velocity", *, use_beam_pair_load=False, wall_friction=None):
    if steps < 1:
        raise ValueError("at least one accepted step required")
    meta = torch.load(path, weights_only=True, map_location="cpu")["meta"]
    if meta.get("reconstruct_channel_shear") and meta.get("channel_row_layout") != "centred":
        raise ValueError("checkpoint uses the earlier uncentred channel geometry")
    result = {"initial_settings": meta, "runs": []}
    if use_beam_pair_load:
        if vary == "use_beam_pair_load":
            raise ValueError("cannot both fix and vary the beam load")
        result["fixed_settings"] = {"use_beam_pair_load": True}
    if wall_friction is not None:
        if vary in ("fluid_wall_friction", "reconstruct_channel_shear") or not 0. <= wall_friction <= 1.:
            raise ValueError("fixed wall friction must lie in [0,1] and be independent of the varied setting")
        result.setdefault("fixed_settings", {})["fluid_wall_friction"] = wall_friction
    common = None
    case = build_case(meta["dx"], meta["u_mean"], meta["c0"], meta["ratio"],
                      meta.get("ae", 5600.), meta.get("ramp_time", 1.))
    case.half_cell_clamp = meta.get("half_cell_clamp", False)
    case.measure_beam_pair_work = True
    for enabled in (False, True):
        use_iterate = enabled if vary == "iterate_wall_velocity" else meta.get("iterate_wall_velocity", False)
        case.reflected_outlet = enabled if vary == "reflected_outlet" else meta.get("reflected_outlet", False)
        case.lattice_cylinder_support = enabled if vary == "lattice_cylinder_support" else meta.get("lattice_cylinder_support", False)
        case.lattice_beam_support = enabled if vary == "lattice_beam_support" else meta.get("lattice_beam_support", False)
        case.fluid_wall_friction = float(enabled) if vary == "fluid_wall_friction" else meta.get("fluid_wall_friction", 0.)
        case.reconstruct_channel_shear = enabled if vary == "reconstruct_channel_shear" else meta.get("reconstruct_channel_shear", False)
        if wall_friction is not None:
            case.fluid_wall_friction = wall_friction
        if vary == "reconstruct_channel_shear":
            case.fluid_wall_friction = 1.
        pair_load = use_beam_pair_load or meta.get("use_beam_pair_load", False)
        case.use_beam_pair_load = enabled if vary == "use_beam_pair_load" else pair_load
        case.rotating_beam_faces = (enabled if vary == "rotating_beam_faces" else
                                    meta.get("rotating_beam_faces", False))
        state = initial_state(case)
        previous, restored = load_checkpoint(path, state)
        if restored != meta or previous["t"][-1] != state.time:
            raise ValueError("inconsistent checkpoint metadata or physical time")
        start = state.time
        result["initial_step"] = len(previous["t"])
        initial_particles = len(state.fluid_pos)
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
        endpoints = {"t": start, "n_fluid": initial_particles}
        series = {k: [endpoints.get(k, 0.)] + list(v) for k, v in hist.items()}
        work = interface_work_window(series, 0)
        result["runs"].append(dict(**{vary: enabled}, work=work,
            coupling=coupling_window(hist, 0, case.beam_length),
            particle_balance=particle_balance_window(series, 0),
            peak_speed_m_s=float(np.max(hist["max_speed"])), tip_wall_exit=first_tip_wall_exit(hist, case),
            terminal_tip_m=[hist["tip_x"][-1], hist["tip_y"][-1]]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    choices = ["iterate_wall_velocity", "reflected_outlet", "lattice_cylinder_support",
               "lattice_beam_support", "fluid_wall_friction", "reconstruct_channel_shear",
               "use_beam_pair_load", "rotating_beam_faces"]
    parser.add_argument("--vary", choices=choices, default="iterate_wall_velocity")
    parser.add_argument("--use-beam-pair-load", action="store_true",
                        help="fix pair-driven loading in both branches")
    parser.add_argument("--wall-friction", type=float, help="set the common fluid-wall viscosity blend in both branches")
    args = parser.parse_args()
    result = probe(args.checkpoint, args.steps, args.vary,
                   use_beam_pair_load=args.use_beam_pair_load, wall_friction=args.wall_friction)
    print(json.dumps(result, indent=2, allow_nan=False))
