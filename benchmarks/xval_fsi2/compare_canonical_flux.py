"""Attribute baseline channel inventory changes to inlet and outlet particle volumes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_particle_flux import audit


def measure(blob):
    history = blob["history"]
    t = np.asarray(history["t"])
    first = int(np.searchsorted(t, 15.))
    if first >= len(t) or abs(t[-1]-25.) > blob["meta"]["dx"]*.1:
        raise ValueError("expected full canonical 15–25 s comparison")
    start, finish = (audit(blob, float(t[i])) for i in (first, -1))
    added = finish["reconstructed_injections"] - start["reconstructed_injections"]
    removed = finish["inferred_removals"] - start["inferred_removals"]
    change = finish["final_particles"] - start["final_particles"]
    area = blob["meta"]["dx"]**2
    if added-removed != change:
        raise ValueError("inventory does not close")
    observed = {}
    for name, reference in (("injected", added), ("removed", removed)):
        if name in history:
            trace = np.asarray(history[name], dtype=float)
            if len(trace) != len(t):
                raise ValueError("event history must be aligned with the accepted sample times")
            sample = trace[first+1:]
            if np.isfinite(sample).all():
                observed[name] = int(sample.sum())
                if observed[name] != reference:
                    raise ValueError("recorded event count differs from the independent budget")
    return dict(spacing_m=blob["meta"]["dx"], start_s=start["end_s"], end_s=finish["end_s"],
                window_injections=added, window_removals=removed, window_particle_change=change,
                window_event_checks=observed, emitted_area_m2=area*added, removed_area_m2=area*removed,
                inventory_change_m2=area*change, analytic_inlet_m2=finish["reference_inlet_area_m2"]-start["reference_inlet_area_m2"],
                full_clock=finish)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--archive", type=Path, help="directory with the saved row clocks and canonical NPZ histories")
    args = parser.parse_args()
    if bool(args.checkpoints) == bool(args.archive):
        parser.error("select checkpoints or an archive directory")
    if args.archive:
        records = json.loads((args.archive / "canonical-spacing-row-clocks.json").read_text())
        rows = []
        for record in records:
            with np.load(args.archive / record["history"]) as history:
                rows.append(measure(dict(history=history, meta=record["settings"], tensors={
                    "inflow_deficit_rows": torch.tensor(record["row_remainders_m"], dtype=torch.float64)
                })))
    else:
        rows = [measure(torch.load(p, weights_only=True, map_location="cpu")) for p in args.checkpoints]
    print(json.dumps(rows, indent=2, allow_nan=False))
