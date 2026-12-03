"""Measure particle balance and interface work on matched rotating-face FSI2 runs."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(directory, *, compare_wall_velocity=False):
    results = []
    observed_time = None
    common_case = None
    settings = (
        "solver",
        "max_iter",
        "tol",
        "rotating_beam_faces",
        "use_beam_pair_load",
        "reconstruct_channel_shear",
        "fluid_wall_friction",
        "lattice_beam_support",
        "lattice_cylinder_support",
        "reflected_outlet" if compare_wall_velocity else "iterate_wall_velocity",
    )
    varying = "iterate_wall_velocity" if compare_wall_velocity else "reflected_outlet"
    if compare_wall_velocity:
        names = ("reflected-rotating-pair-dx002-25s", "reflected-rotating-iterate-dx002-25s")
    else:
        names = ("rotating-pair-surface-dx002-25s", "reflected-rotating-pair-dx002-25s")
    for enabled, name in enumerate(names):
        report = json.loads((directory / (name + ".json")).read_text())
        run = report["run"]
        # The case report includes the terminal fluid count along with its input parameters.
        controls = [
            {k: v for k, v in report["case"].items() if k != "n_fluid"},
            *[run[k] for k in settings],
        ]
        if common_case is None:
            common_case = controls
        if (
            common_case != controls
            or run[varying] != bool(enabled)
            or (compare_wall_velocity and not run["reflected_outlet"])
            or not (run["rotating_beam_faces"] and run["use_beam_pair_load"])
        ):
            raise ValueError("runs must share the case and rotating pair treatment")
        with np.load(directory / (name + ".npz")) as a:
            t = a["t"]
            if observed_time is None:
                observed_time = t
            if (
                not np.array_equal(t, observed_time)
                or t[-1] < 24.999
                or t[0] > 0.002
                or not np.all(np.diff(t) > 0)
            ):
                raise ValueError(
                    "both histories must follow the full common time grid through 25 s"
                )
            first = int(t.searchsorted(15.0))
            count = a["n_fluid"]
            if len(t) != run["requested_steps"] or count[-1] != report["case"]["n_fluid"]:
                raise ValueError("history differs from the completed case report")
            defect = np.diff(count) - a["injected"][1:] + a["removed"][1:]
            cumulative = []
            for second in range(16, 26):
                end = int(t.searchsorted(second, side="right"))
                step = slice(first + 1, end)
                applied, pair = a["applied_nodal_work_J_m"][step], a["beam_pair_work_J_m"][step]
                cumulative.append(
                    dict(
                        until_s=float(t[end - 1]),
                        particle_count=int(count[end - 1]),
                        count_change=int(count[end - 1] - count[first]),
                        injected=int(a["injected"][step].sum()),
                        removed=int(a["removed"][step].sum()),
                        absolute_applied_minus_pair_J_m=float(np.abs(applied - pair).sum()),
                    )
                )
            if not np.isclose(
                cumulative[-1]["absolute_applied_minus_pair_J_m"],
                report["interface_work"]["absolute_applied_minus_pair_work_J_m"],
                rtol=1e-12,
                atol=1e-16,
            ):
                raise ValueError("replayed work differs from the window report")
            if any(row["count_change"] != row["injected"] - row["removed"] for row in cumulative):
                raise ValueError("window particle inventory does not close")
            results.append(
                dict(
                    reflected_outlet=run["reflected_outlet"],
                    samples=len(t),
                    observed_from_s=float(t[first]),
                    maximum_step_count_defect=int(np.max(np.abs(defect))),
                    minimum_wall_clearance_m=float(
                        min(a["beam_bottom_clearance_m"].min(), a["beam_top_clearance_m"].min())
                    ),
                    unconverged_window_steps=int((a["coupling_converged"][first:] == 0).sum()),
                    initial_window_particles=int(count[first]),
                    cumulative=cumulative,
                    transverse_half_range_m=float(np.ptp(a["tip_y"][first:]) * 0.5),
                    periodicity=report["gate"]["periodicity"],
                    reference_status=report["gate"]["status"],
                )
            )
            if compare_wall_velocity:
                results[-1]["iterate_wall_velocity"] = run["iterate_wall_velocity"]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare-wall-velocity", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, compare_wall_velocity=args.compare_wall_velocity), indent=2, allow_nan=False))
