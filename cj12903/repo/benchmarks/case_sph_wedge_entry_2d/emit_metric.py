#!/usr/bin/env python3
"""Emit the TensorBench metric document of one wedge-entry ensemble artefact.

Why
---
The platform's L4 benchmark criterion (``tools/maturity_gate/benchmark_source.py``
in TensorPlatform, reached through ``GET /tensor/bench/l4-verdict/{mission_id}``)
does **not** read the numbers an agent claims.  It re-computes ref/got/error from
the *raw stdout of a cluster job*: the ingest endpoint (``POST
/tensor/bench/results``) takes the workload stdout, extracts one JSON document
from it and evaluates the metric pointers declared in the benchmark spec.

So a benchmark row is only worth anything when the job itself prints the
measured value.  This script is the last line of the workload command:

    python3 benchmarks/case_sph_wedge_entry_2d/ensemble_peak.py \
        --dx 0.001 --frames 61 --threads 8 --out <dir> && \
    python3 benchmarks/case_sph_wedge_entry_2d/emit_metric.py \
        --artifact <dir>/ensemble_dx1mm_c0v20.json

It prints a single JSON document holding the measured peak (``got``), the
reference value read from ``refs.json`` (``ref``) and the estimator
uncertainty that decides whether the grid is judgeable at all.

Nothing is typed in: the measured value comes from the artefact the job has just
written, the reference comes from the provenance file, and the uncertainty is
the same recomputation the in-repo acceptance test performs.
"""

from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
REFS = ROOT / "benchmarks" / "case_sph_wedge_entry_2d" / "refs.json"
FRAME_COUNT = "61"
TOLERANCE = 0.15


def reference_q(refs_path: pathlib.Path = REFS) -> tuple[float, str]:
    """The tracked secondary Zhao & Faltinsen (1993) composite value, in q units."""
    refs = json.loads(pathlib.Path(refs_path).read_text())
    zf = next(r for r in refs["references"] if r["id"] == "zhao_faltinsen_1993")
    sec = zf["beta30_via_open_source"]
    return float(sec["value_q_units"]), sec["source_ref"]


def document(artifact_path: pathlib.Path, refs_path: pathlib.Path = REFS) -> dict:
    art = json.loads(pathlib.Path(artifact_path).read_text())
    frame = art["by_frames"][FRAME_COUNT]
    band = frame["resolution_band"]
    spread = float(band["spread_rel"])
    jackknife = float(frame.get("jackknife_rel") or 0.0)
    uncertainty = max(spread, jackknife)
    ref_q, source_ref = reference_q(refs_path)
    return {
        "case": "CASE-SPH-WEDGE-ENTRY-2D",
        "metric": "cp_peak",
        "unit": "q",
        "got": {"cp_peak": float(band["peak_median"])},
        "ref": {"cp_peak": ref_q},
        "grid": {
            "dx": float(art["config"]["dx"]),
            "threads": (art.get("environment") or {}).get("threads"),
            "frames": int(art["config"].get("frames") or FRAME_COUNT),
            "steps": art.get("steps"),
            "wall_seconds": art.get("wall_seconds"),
        },
        "estimator": {
            "spread_rel": spread,
            "jackknife_rel": jackknife,
            "uncertainty": uncertainty,
            "judgeable": uncertainty <= TOLERANCE,
            "tolerance_rel": TOLERANCE,
        },
        "provenance": {
            "reference_source": source_ref,
            "reference_note": ("tracked secondary value reproducing the Zhao & "
                               "Faltinsen (1993) composite solution; the 1993 "
                               "primary cell stays WITHHELD in refs.json"),
            "artifact": str(artifact_path),
            "artifact_script": art.get("script"),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=pathlib.Path, required=True)
    ap.add_argument("--refs", type=pathlib.Path, default=REFS)
    args = ap.parse_args(argv)
    doc = document(args.artifact, args.refs)
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
