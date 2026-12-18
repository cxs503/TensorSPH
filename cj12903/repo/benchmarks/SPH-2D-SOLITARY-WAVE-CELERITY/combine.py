#!/usr/bin/env python3
"""Combine per-resolution results (results_16/24/32.json) into results.json.

The full 3-resolution run was split into three parallel cluster jobs (one per
resolution, 4 threads each) to isolate the glibc heap-corruption crash seen in
the 16-thread run.  This script merges the per-resolution records into the
single ``results.json`` that ``analyze.py`` / ``gen_report.py`` expect.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = json.loads((HERE / "case.json").read_text())
C_REF = CASE["ref"][0]["value"]
REL_TOL = CASE["tolerance"]["rel_tol"]
MISSION_ID = 30970


def main() -> int:
    parts = []
    for hdx in (16, 24, 32):
        p = HERE / f"results_{hdx}.json"
        if not p.exists():
            print(f"missing {p.name} -- job for H/dx={hdx} did not produce output")
            continue
        rec = json.loads(p.read_text())
        parts.extend(rec["resolutions"])
    if not parts:
        print("no per-resolution results found")
        return 2

    # sort by H_over_dx
    parts.sort(key=lambda r: r["H_over_dx"])
    all_pass = all(r.get("celerity_pass", False) for r in parts)
    record = {
        "mission_id": MISSION_ID,
        "code": CASE["code"],
        "c_ref": C_REF,
        "rel_tol": REL_TOL,
        "all_pass": all_pass,
        "resolutions": parts,
    }
    (HERE / "results.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"combined {len(parts)} resolutions -> {HERE / 'results.json'}")
    for r in parts:
        print(f"  H/dx={r['H_over_dx']}: c={r.get('celerity_measured', float('nan')):.4f} "
              f"rel_err={r.get('celerity_rel_error', float('nan')):.4%} "
              f"pass={r.get('celerity_pass', False)}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
