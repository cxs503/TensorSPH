"""Rebuild both 15–25 s baseline windows from their complete time histories."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_canonical_window import audit


def compare(root):
    rows = []
    baseline = None
    for tag, spacing in (("dx002", .02), ("dx001", .01)):
        prefix = root / f"canonical_{tag}_25s"
        info = json.loads(prefix.with_suffix(".json").read_text())
        case, run = info["case"], info["run"]
        controls = [case[key] for key in ("u_mean", "c0", "rho_s_over_rho_f", "Ae", "ramp_time")]
        controls += [run[key] for key in ("solver", "max_iter", "tol")]
        if case["dx"] != spacing or (baseline is not None and baseline != controls):
            raise ValueError("expected matched operating conditions and the declared spacings")
        baseline = controls
        with np.load(prefix.with_suffix(".npz")) as history:
            result = audit(info, history)
            t = history["t"]
            inside = t >= result["window"]["t_start"]
            # The transverse displacement is relative to the original height 0.2 m.
            y = .2 + history["tip_y"]
            outside = (y < 0) | (y > .41)
            balance = result["particle_balance"]
            gate = result["gate"]
            rows.append(dict(dx_m=info["case"]["dx"], dt_s=info["case"]["dt"],
                             samples=len(t), start_s=float(t[inside][0]), end_s=float(t[-1]),
                             wall_exit=gate.get("first_tip_wall_exit"),
                             minimum_tip_height_m=float(y.min()), maximum_tip_height_m=float(y.max()),
                             centreline_outside_steps=int(outside.sum()),
                             window_initial_particles=balance["initial_particles"],
                             window_final_particles=balance["final_particles"],
                             final_over_initial_inventory=balance["final_particles"]/balance["initial_particles"],
                             peak_window_speed_m_s=result["peak_particle_speed_m_s"],
                             failed_window_iterations=result["coupling"]["unconverged_steps"],
                             tip_y_half_range_m=result["window"]["tip_y_amplitude"],
                             reference_frequency_hz=result["frequency"]["tip_y"]["reference_hz"],
                             reference_status=gate["status"], reasons=gate["reasons"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root), indent=2, allow_nan=False))
