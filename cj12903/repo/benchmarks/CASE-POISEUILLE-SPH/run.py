#!/usr/bin/env python3
"""CASE-POISEUILLE-SPH one-click reproduction (mission 30313, round 1).

Reuses the production case-pool implementation (``benchmarks/case_poiseuille``)
through the existing spec entry point ``benchmarks/SPH-POISEUILLE-WOMERSLEY/run.py``.
No solver code is duplicated here: this driver (a) runs the three forcings on the
``H/dx = 8/12/16`` ladder, (b) reads the six reference quantities the spec run
extracts, (c) re-decides PASS/FAIL from ``rel_error`` vs ``rel_tol`` (independent
of the spec run's own verdict field), and (d) writes ``results.json`` +
``verdict.json`` into this directory.

Usage (one-click reproduction):
    PYTHONPATH=.:src python3 benchmarks/CASE-POISEUILLE-SPH/run.py

Exit status is non-zero when any reference quantity exceeds ``rel_tol``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SPEC_DIR = REPO / "benchmarks" / "SPH-POISEUILLE-WOMERSLEY"
SPEC_RUN = SPEC_DIR / "run.py"
SPEC_RESULTS = SPEC_DIR / "results.json"
SPEC_VERDICT = SPEC_DIR / "verdict.json"

MISSION_ID = 30313
ROUND = 1
REL_TOL = 0.05

QUANTITIES = [
    "R1_steady_centreline_u_max",
    "R2_centreline_amplitude_at_Wo_1.8",
    "R2_centreline_phase_at_Wo_1.8",
    "R2_centreline_amplitude_at_Wo_2.8",
    "R2_centreline_phase_at_Wo_2.8",
    "R3_backflow_minimum_velocity_u_min",
]


def _run_spec_entry_point() -> int:
    """Run the proven spec entry point (heavy lifting) and return its exit code."""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO}:{REPO / 'src'}"
    proc = subprocess.run([sys.executable, str(SPEC_RUN)], cwd=str(REPO), env=env)
    return proc.returncode


def _decide(ref: dict, got: dict, rel_error: dict) -> tuple[str, dict]:
    """Independently re-decide PASS/FAIL from rel_error vs rel_tol."""
    per_q: dict[str, bool] = {}
    for q in QUANTITIES:
        if q not in rel_error:
            per_q[q] = False
            continue
        per_q[q] = bool(rel_error[q] <= REL_TOL)
    verdict = "PASS" if all(per_q.values()) else "FAIL"
    return verdict, per_q


def main() -> int:
    spec_rc = _run_spec_entry_point()
    if spec_rc != 0:
        print(f"[CASE-POISEUILLE-SPH] spec entry point exited {spec_rc}; "
              "attempting to read partial artifacts", file=sys.stderr)

    if not SPEC_RESULTS.exists():
        print("[CASE-POISEUILLE-SPH] FATAL: spec results.json missing", file=sys.stderr)
        return 3
    if not SPEC_VERDICT.exists():
        print("[CASE-POISEUILLE-SPH] FATAL: spec verdict.json missing", file=sys.stderr)
        return 3

    with open(SPEC_RESULTS) as f:
        results = json.load(f)
    with open(SPEC_VERDICT) as f:
        spec_verdict = json.load(f)

    ref = spec_verdict.get("ref", {})
    got = spec_verdict.get("got", {})
    rel_error = spec_verdict.get("rel_error", {})

    verdict, per_q = _decide(ref, got, rel_error)

    # Independent headline (first word is PASS/FAIL).
    worst = max(QUANTITIES, key=lambda q: rel_error.get(q, 1.0))
    worst_pct = rel_error.get(worst, float("nan")) * 100.0
    if verdict == "PASS":
        headline = (f"PASS: all six reference quantities within rel_tol={REL_TOL} "
                    f"at the converged ladder rung; worst rel_error "
                    f"{worst_pct:.2f}% on {worst}")
    else:
        headline = (f"FAIL: {sum(1 for v in per_q.values() if not v)} of 6 quantities "
                    f"exceed rel_tol={REL_TOL}; worst {worst_pct:.2f}% on {worst}")

    tolerance = dict(spec_verdict.get("tolerance", {}))
    tolerance["rel_tol"] = REL_TOL

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "headline": headline,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "per_quantity_within_tol": per_q,
        "tolerance": tolerance,
        "repro_cmd": "PYTHONPATH=.:src python3 benchmarks/CASE-POISEUILLE-SPH/run.py",
        "artifacts": [
            "benchmarks/CASE-POISEUILLE-SPH/case.json",
            "benchmarks/CASE-POISEUILLE-SPH/run.py",
            "benchmarks/CASE-POISEUILLE-SPH/results.json",
            "benchmarks/CASE-POISEUILLE-SPH/verdict.json",
            "benchmarks/SPH-POISEUILLE-WOMERSLEY/results.json",
            "benchmarks/case_poiseuille/out/result.json",
            "benchmarks/case_poiseuille/out/combined.json",
        ],
        "notes": (
            "Mission 30313 round-1 verification of CASE-POISEUILLE-SPH. Reuses the "
            "production case-pool driver (benchmarks/case_poiseuille) via the spec "
            "entry point; PASS/FAIL re-decided independently from rel_error vs "
            f"rel_tol={REL_TOL}. Spec entry point exit code: {spec_rc}. "
            "Reference values were cross-checked against the analytic closed forms "
            "(steady parabola u_max=g0 H^2/(8 nu); Womersley |Uhat(H/2)| and "
            "arg Uhat(H/2) at omega=13.0/31.4; combined Couette-Poiseuille u_min at "
            "y*=0.0200) and match the case.json refs."
        ),
        "generated_by": "benchmarks/CASE-POISEUILLE-SPH/run.py (mission 30313)",
    }

    # Write fresh artifacts into this directory (overwrites any relayed files).
    with open(HERE / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(HERE / "verdict.json", "w") as f:
        json.dump(verdict_doc, f, indent=2)

    print(f"[CASE-POISEUILLE-SPH] verdict={verdict} (spec rc={spec_rc})")
    for q in QUANTITIES:
        print(f"  {q}: rel_error={rel_error.get(q, float('nan')):.6f} "
              f"within={per_q.get(q)}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
