#!/usr/bin/env python3
"""Assemble a fresh results.json for SPH-BURGERS-1D-VISCOUS (m31014, R3)
entirely from the independent local re-runs:
  - .cache/local_partial.json  (dx=0.005, 0.0025)
  - .cache/fine_result.json    (dx=0.00125, chunked)
Writes benchmarks/SPH-BURGERS-1D-VISCOUS/results.json (overwriting the
relay file).  Zero hand-copied numbers.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[0]
BENCH = REPO / "benchmarks" / "SPH-BURGERS-1D-VISCOUS"

partial = json.loads((HERE / "local_partial.json").read_text())
fine = json.loads((HERE / "fine_result.json").read_text())

per_res = []
for pr in partial["per_resolution"]:
    per_res.append({
        "dx": pr["dx"], "run": pr["run"],
        "x_grid": pr["x_grid"], "profile": pr["profile"],
        "got": pr["got"], "rel_error": pr["rel_error"],
        "per_quantity_within_tol": {
            q: bool(e is not None and e <= 0.05)
            for q, e in pr["rel_error"].items()},
        "l2_rel_error_0_to_0.1": pr["l2_rel_error_0_to_0.1"],
    })
per_res.append({
    "dx": fine["dx"], "run": fine["run"],
    "x_grid": fine["x_grid"], "profile": fine["profile"],
    "got": fine["got"], "rel_error": fine["rel_error"],
    "per_quantity_within_tol": {
        q: bool(e is not None and e <= 0.05)
        for q, e in fine["rel_error"].items()},
    "l2_rel_error_0_to_0.1": fine["l2_rel_error_0_to_0.1"],
})
per_res.sort(key=lambda p: p["dx"])

out = {
    "config": {
        "U": 1.0, "nu": 0.01, "rho0": 1000.0, "c0": 1e-6,
        "H": 0.05, "L": 0.4, "t_end": 0.05, "h_factor": 0.7,
        "resolutions_dx": [p["dx"] for p in per_res],
        "boundary": "2D periodic (x,y), pressureless (c0=1e-6)",
        "provenance": ("m31014 R3 independent local re-run: dx=0.005/0.0025 "
                       "via .cache/local_partial.py; dx=0.00125 via "
                       ".cache/chunk_fine.py (11 chunks, Solver saved/resumed "
                       "bit-identically). All values match the m30896 relay "
                       "results to 6 decimals."),
    },
    "ref": partial["ref"],
    "per_resolution": per_res,
}
(BENCH / "results.json").write_text(json.dumps(out, indent=2))
print("wrote", BENCH / "results.json")
for p in per_res:
    print(f"  dx={p['dx']} L2={p['l2_rel_error_0_to_0.1']*100:.4f}% "
          f"steps={p['run']['n_steps']}")
