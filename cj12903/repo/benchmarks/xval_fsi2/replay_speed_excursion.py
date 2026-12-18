"""Locate the fastest fluid particles during the archived FSI2 fine-grid speed excursion."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_similarity_corrected import (BLOWUP_MACH_LIMIT, build_case, initial_state,
                                      load_checkpoint, run_fsi2_strong)
from tensorsph.fsi2_modal import transverse_tip_projection


def replay(checkpoint, assets):
    stem = "reflected-half-clamp-dx001"
    controls = json.loads((assets/f"{stem}-controls.json").read_bytes())
    case = build_case(controls["dx"], controls["u_mean"], controls["c0"], controls["ratio"],
                      controls["ae"], controls["ramp_time"])
    case.half_cell_clamp = True
    case.reflected_outlet = True
    state = initial_state(case)
    history, meta = load_checkpoint(checkpoint, state)
    if meta != controls:
        raise ValueError("checkpoint controls differ from the archived fine-grid trajectory")
    first = len(history["t"])
    limit = case.sound_speed*BLOWUP_MACH_LIMIT
    _, weights = transverse_tip_projection(case)
    with np.load(assets/f"{stem}-35s.npz") as data:
        if first != round(25./case.dt()) or history["t"][-1] != state.time:
            raise ValueError("expected the complete 25-second checkpoint")
        for key in history:
            np.testing.assert_array_equal(history[key], data[key][:first])
        speed = data["max_speed"]
        hits = np.flatnonzero(speed[first:] > limit)+first
        if not len(hits) or hits[-1]+1 >= len(speed):
            raise ValueError("expected a speed excursion bracketed by accepted samples")
        rows = []
        start, stop = hits[0]-1, hits[-1]+1
        while first <= stop:
            count = min(200, start-first) if first < start else 1
            state, chunk = run_fsi2_strong(case, count, interface_solver=meta["solver"],
                                           max_iter=meta["max_iter"], tol=meta["tol"], state=state,
                                           stop_on_abort=True, tip_mode_weights=weights)
            if chunk["n_steps"] != count:
                raise ValueError("incomplete replay")
            for key, values in chunk["history"].items():
                np.testing.assert_array_equal(values, data[key][first:first+count])
            first += count
            if first-1 >= start:
                speeds = state.fluid_vel.norm(dim=1)
                i = int(torch.argmax(speeds))
                x, y = state.fluid_pos[i].tolist()
                rows.append(dict(time_s=state.time, position_m=[x,y], velocity_m_s=state.fluid_vel[i].tolist(),
                                 speed_m_s=float(speeds[i]), particles_above_limit=int((speeds>limit).sum()),
                                 nearest_beam_node_m=float((state.beam_nodes-state.fluid_pos[i]).norm(dim=1).min()),
                                 distance_to_channel_wall_m=min(y,case.channel_height-y),
                                 outlet_distance_m=case.channel_length-x))
    return dict(speed_limit_m_s=limit, first_checkpoint_samples=len(history["t"]),
                verified_through_s=state.time, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = replay(args.checkpoint, args.assets)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("particle excursion differs from the archived replay")
    print(json.dumps(result, indent=2, allow_nan=False))
