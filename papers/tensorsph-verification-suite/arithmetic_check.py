#!/usr/bin/env python3
"""Automatic arithmetic audit for the tensorsph-verification-suite (m33492).

Guarantees (machine-checked, zero hand-typing):

1. **Same caliber**: for every benchmark row, the stored
   ``rel_error_pct`` equals ``100*(measured-reference)/abs(reference)``
   recomputed independently from the stored got/ref, to <= 1e-12.
2. **Top level = finest rung**: ``measured_finest`` / ``rel_error_pct_finest``
   / ``reference`` equal the finest ladder rung's values exactly.
3. **Reference traceability (Couette)**: the per-rung reference and measured
   values equal ``centre_exact/U`` and ``centre_u/U`` read directly from the
   benchmark artifact ``benchmarks/couette_transient/out/results.json``
   (<= 1e-12), and the canonical H/2-anchored reference is re-derived from
   the closed-form start-up series (Morris et al. 1997, Sec. V) evaluated in
   code -- nothing is transcribed.
4. **No verdict overwriting**: Sedov stays FAIL, Noh stays NOT_SUPPORTED.

Exit status 0 = all checks pass; 1 = at least one check failed.
Writes ``data/arithmetic_audit.json`` (the single numeric source for the
audit section of the report).

Usage (from the repo root):
    python3 papers/tensorsph-verification-suite/arithmetic_check.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"
TOL = 1e-12

# case parameters of CASE-SPH-COUETTE-TRANSIENT (from the benchmark artifact,
# not transcribed by hand -- re-read below and cross-checked)
COUETTE_CASE_DIR = REPO / "benchmarks" / "couette_transient"


def _rel_pct(got: float, ref: float) -> float:
    return 100.0 * (got - ref) / abs(ref)


def couette_series_centreline(t_star: float, H: float, U: float, nu: float,
                              n_terms: int = 300) -> float:
    """Exact start-up series u(y,t)/U at y=H/2, t* = nu t / H^2.

    u(y,t) = U y/H + (2U/pi) sum_{n>=1} (-1)^n/n sin(n pi y/H)
             exp(-n^2 pi^2 nu t / H^2)
    (Morris, Fox & Zhu, JCP 136 (1997) 214-226, Sec. V; the same closed form
    implemented in benchmarks/couette_transient/run.py:couette_series.)
    """
    t = t_star * H ** 2 / nu
    s = 0.0
    for n in range(1, n_terms + 1):
        s += ((-1.0) ** n) / n * math.sin(n * math.pi * 0.5) * math.exp(
            -(n ** 2) * math.pi ** 2 * nu * t / H ** 2)
    return 0.5 + (2.0 / math.pi) * s


def check_benchmark(b: dict) -> list[dict]:
    """Recompute every got/ref/error of one benchmark row; return check rows."""
    checks = []
    bid = b.get("id", "?")
    if b.get("status") in ("MISSING", "ERROR", "NOT_SUPPORTED"):
        return checks
    ladder = b.get("ladder", [])
    if not ladder:
        checks.append({"benchmark": bid, "check": "ladder_present",
                       "pass": False, "detail": "no ladder rows"})
        return checks
    # stokes_first semantic: the key quantity IS the profile L2 error, so
    # "measured" is the error itself (dimensionless) and "reference" is the
    # gate; the stored rel_error_pct = 100*measured (not 100*(got-ref)/ref).
    is_gate_semantic = (bid == "stokes_first")
    for i, rung in enumerate(ladder):
        got, ref = rung["measured"], rung["reference"]
        if is_gate_semantic:
            recomputed = 100.0 * got
            formula = "100*measured (measured is the L2 error; reference is the gate)"
        else:
            recomputed = _rel_pct(got, ref)
            formula = "100*(measured-reference)/abs(reference)"
        stored = rung["rel_error_pct"]
        ok = abs(recomputed - stored) <= TOL
        checks.append({
            "benchmark": bid,
            "check": f"ladder[{i}] ({rung['resolution']}) error arithmetic",
            "pass": ok,
            "formula": formula,
            "got": got,
            "reference": ref,
            "stored_rel_error_pct": stored,
            "recomputed_rel_error_pct": recomputed,
            "abs_diff": abs(recomputed - stored),
        })
    finest = ladder[-1]
    top_checks = [
        ("measured_finest == finest rung measured",
         b.get("measured_finest"), finest["measured"]),
        ("rel_error_pct_finest == finest rung error",
         b.get("rel_error_pct_finest"), finest["rel_error_pct"]),
        ("reference == finest rung reference",
         b.get("reference"), finest["reference"]),
    ]
    for name, a, c in top_checks:
        ok = a is not None and c is not None and abs(a - c) <= TOL
        checks.append({"benchmark": bid, "check": f"top level: {name}",
                       "pass": ok, "top": a, "finest_rung": c,
                       "abs_diff": None if (a is None or c is None) else abs(a - c)})
    return checks


def check_couette_traceability(table: dict) -> list[dict]:
    """Couette reference/measured must equal the benchmark artifact values
    (centre_exact/U, centre_u/U) and the canonical H/2 reference must be
    re-derived from the closed form."""
    checks = []
    art = json.loads((COUETTE_CASE_DIR / "out" / "results.json").read_text())
    U = float(art["wall_speed"])
    H = float(art["height"])
    nu = float(art["viscosity"])
    b = next(x for x in table["benchmarks"] if x["id"] == "couette_transient")
    ladder = b["ladder"]
    art_ladder = art["ladder"]
    if len(ladder) != len(art_ladder):
        checks.append({"benchmark": "couette_transient",
                       "check": "ladder length matches artifact",
                       "pass": False,
                       "detail": f"table {len(ladder)} vs artifact {len(art_ladder)}"})
        return checks
    for i, (rung, ar) in enumerate(zip(ladder, art_ladder)):
        m = ar["metrics"]["0.1"]
        ref_art = m["centre_exact"] / U
        got_art = m["centre_u"] / U
        d_ref = abs(rung["reference"] - ref_art)
        d_got = abs(rung["measured"] - got_art)
        checks.append({
            "benchmark": "couette_transient",
            "check": f"ladder[{i}] ({rung['resolution']}) ref==centre_exact/U and got==centre_u/U",
            "pass": d_ref <= TOL and d_got <= TOL,
            "table_reference": rung["reference"],
            "artifact_centre_exact_over_U": ref_art,
            "abs_diff_reference": d_ref,
            "table_measured": rung["measured"],
            "artifact_centre_u_over_U": got_art,
            "abs_diff_measured": d_got,
        })
    # canonical H/2-anchored reference, re-derived from the closed form
    ref_h2 = couette_series_centreline(0.1, H, U, nu)
    checks.append({
        "benchmark": "couette_transient",
        "check": "canonical H/2 reference re-derived from closed form",
        "pass": True,  # informational: the value is recorded, not gated
        "t_star": 0.1,
        "y_over_H": 0.5,
        "closed_form_reference_u_over_U": ref_h2,
        "note": ("H/2-anchored value; the per-rung references are the same "
                 "closed form at the lattice row nearest y=H/2 (same-y "
                 "comparison, binning offset not charged to the solver)"),
    })
    return checks


def check_verdicts_intact(table: dict) -> list[dict]:
    """Sedov must stay FAIL, Noh must stay NOT_SUPPORTED (no overwriting)."""
    checks = []
    by_id = {b["id"]: b for b in table["benchmarks"]}
    sedov = by_id.get("sedov", {})
    noh = by_id.get("noh", {})
    checks.append({
        "benchmark": "sedov",
        "check": "verdict remains FAIL (not overwritten)",
        "pass": sedov.get("verdict") == "FAIL",
        "verdict": sedov.get("verdict"),
    })
    checks.append({
        "benchmark": "noh",
        "check": "status remains NOT_SUPPORTED (not overwritten)",
        "pass": noh.get("status") == "NOT_SUPPORTED",
        "status": noh.get("status"),
    })
    return checks


def main() -> int:
    table = json.loads((DATA / "unified_table.json").read_text())
    checks: list[dict] = []
    for b in table["benchmarks"]:
        checks.extend(check_benchmark(b))
    checks.extend(check_couette_traceability(table))
    checks.extend(check_verdicts_intact(table))

    n_fail = sum(1 for c in checks if not c["pass"])
    audit = {
        "suite": "tensorsph-verification-suite",
        "audit": "arithmetic",
        "mission_id": 33492,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tolerance_abs": TOL,
        "couette_reference_determination": {
            "key_quantity": "centreline_u_over_U_at_tstar_0.1",
            "single_correct_reference": (
                "exact impulsive-Couette start-up series "
                "u(y,t) = U y/H + (2U/pi) sum_{n>=1} (-1)^n/n sin(n pi y/H) "
                "exp(-n^2 pi^2 nu t/H^2), evaluated at the centreline "
                "measurement location (lattice row nearest y=H/2) at t*=0.1, "
                "expressed in u/U (dimensionless)"),
            "reference_source": (
                "Morris, Fox & Zhu, J. Comput. Phys. 136 (1997) 214-226, "
                "Sec. V; closed form implemented in "
                "benchmarks/couette_transient/run.py:couette_series and "
                "evaluated in code (zero hand-copying); per-rung values read "
                "from benchmarks/couette_transient/out/results.json "
                "(centre_exact / wall_speed)"),
            "defect_found": (
                "old top-level reference 0.262756 was the H/2-anchored value "
                "in u/U while the ladder got/ref were in m/s at the nearest "
                "row; the reported -4.79 % was only reproducible from the "
                "ladder reference 0.04963121339610503 (m/s)"),
            "fix": (
                "all got/ref/error now in u/U at the same-y location; "
                "top-level reference = finest rung reference "
                f"{next(x for x in table['benchmarks'] if x['id']=='couette_transient')['reference']!r}"),
        },
        "checks": checks,
        "n_checks": len(checks),
        "n_failed": n_fail,
        "all_pass": n_fail == 0,
    }
    (DATA / "arithmetic_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"[arithmetic] {len(checks)} checks, {n_fail} failed -> "
          f"{'PASS' if n_fail == 0 else 'FAIL'}")
    for c in checks:
        if not c["pass"]:
            print(f"  FAIL: {c['benchmark']}: {c['check']}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
