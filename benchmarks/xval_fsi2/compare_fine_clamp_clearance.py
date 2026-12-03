"""Measure the first resolved boundary crossing at fixed 10 mm spacing in FSI2."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_similarity_corrected import beam_wall_history, build_case, first_tip_wall_exit
from tensorsph.fsi2_similarity import similarity_report


def check_controls(full, half):
    full, half = dict(full), dict(half)
    if full.pop("half_cell_clamp", False) or not half.pop("half_cell_clamp", False):
        raise ValueError("expected the two different clamp placements")
    for controls in (full, half):
        if controls.pop("trapezoidal_beam_traction", False):
            raise ValueError("expected equal beam traction weights")
    if full != half or full["dx"] != .01 or not full["reflected_outlet"]:
        raise ValueError("the cases must match except for clamp placement")
    return full


def inspect(history, n, case):
    keys = ("t", "tip_y", "beam_top_clearance_m", "beam_bottom_clearance_m")
    data = {key: np.asarray(history[key][:n]) for key in keys}
    if any(v.shape != (n,) or not np.isfinite(v).all() for v in data.values()):
        raise ValueError("incomplete physical history")
    t = data["t"]
    if not np.allclose(t, np.arange(1,n+1)*case.dt(), atol=1.e-9, rtol=0.):
        raise ValueError("missing or inconsistent time samples")
    output = {}
    for wall in ("bottom", "top"):
        clearance = data[f"beam_{wall}_clearance_m"]
        outside = np.flatnonzero(clearance < 0.)
        interval = None
        if outside.size:
            i = int(outside[0])
            if i == 0:
                raise ValueError("the first crossing has no preceding sample")
            interval = dict(inside_s=float(t[i-1]), outside_s=float(t[i]),
                            inside_m=float(clearance[i-1]), outside_m=float(clearance[i]))
        output[wall] = dict(minimum_m=float(clearance.min()), first_exit_interval=interval,
                            negative_samples=int(outside.size))
    recorded = beam_wall_history(data)["first_observed_exit"]
    found = [(v["first_exit_interval"]["outside_s"], k) for k,v in output.items() if v["first_exit_interval"]]
    if (min(found) if found else None) != ((recorded["time_s"],recorded["wall"]) if recorded else None):
        raise ArithmeticError("independent sign-change bracket disagrees with the solver diagnostic")
    return dict(walls=output, first_tip_exit=first_tip_wall_exit(data,case),
                tip_displacement_range_m=[float(data['tip_y'].min()),float(data['tip_y'].max())])


def compare(directory, n):
    meta = [json.loads((directory / name).read_text()) for name in
            ("reflected-outlet-dx001-25s-controls.json", "reflected-half-clamp-dx001-controls.json")]
    controls = check_controls(*meta)
    case = build_case(*[controls[k] for k in ("dx","u_mean","c0","ratio","ae","ramp_time")])
    similarity = similarity_report(case)
    if not similarity["passed"]:
        raise ValueError("FSI2 similarity groups differ")
    if n < 2:
        raise ValueError("at least two samples are needed")
    modes = {}
    for label, name in (("full","reflected-outlet-dx001-25s.npz"),("half",f"reflected-half-clamp-dx001-{n}.npz")):
        with np.load(directory / name, allow_pickle=False) as history:
            modes[label] = inspect(history,n,case)
    return dict(dx_m=case.dx, timestep_s=case.dt(), samples=n, end_s=case.dt()*n,
                channel_height_m=case.channel_height, similarity=similarity, controls=controls, clamps=modes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--samples", type=int, default=24000)
    p.add_argument("--check-against", type=Path)
    p.add_argument("--half-replay", type=Path, help="compare a newly simulated half-clamp trajectory prefix")

    args=p.parse_args()
    result=compare(args.assets,args.samples)
    if args.half_replay:
        frozen = args.assets / f"reflected-half-clamp-dx001-{args.samples}.npz"
        with np.load(frozen, allow_pickle=False) as reference, np.load(args.half_replay, allow_pickle=False) as replay:
            steps = len(replay["t"])
            if not 0 < steps <= args.samples:
                raise ValueError("the replay must end within the archived prefix")
            for key in reference.files:
                np.testing.assert_array_equal(replay[key], reference[key][:steps])
    if args.check_against and result != json.loads(args.check_against.read_text()):
        raise ValueError("clearance comparison differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
