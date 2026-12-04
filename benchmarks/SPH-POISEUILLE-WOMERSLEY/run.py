#!/usr/bin/env python3
"""SPH-POISEUILLE-WOMERSLEY -- benchmark-spec wrapper (R1 verification round).

One geometry (H = 0.1 m plane Poiseuille channel), three forcings:

* **R1 constant** ``g = g0``            -> steady parabola + Boussinesq start-up
* **R2 harmonic** ``g = g0 cos(om t)``  -> Womersley periodic state (Wo = 1.8 / 2.8),
  amplitude *and* phase of every row (frequency response)
* **R3 combined** Couette-Poiseuille (moving top wall ``U_w``, reversed ``g < 0``)
  -> superposition of the two linear drivers + interior backflow reversal

This directory is the benchmark-spec entry point.  It **reuses** the production
case-pool implementation in ``benchmarks/case_poiseuille`` (``run.py`` +
``combined.py``) -- no solver code is duplicated here.  It pins the
``case.json`` parameters, runs the three forcings on the ``H/dx = 8/12/16``
ladder, and extracts the six reference quantities into ``results.json`` for the
verdict.

Usage (one-click reproduction):
    PYTHONPATH=.:src python3 benchmarks/SPH-POISEUILLE-WOMERSLEY/run.py

Exit status is non-zero when any reference quantity exceeds ``rel_tol``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from benchmarks.case_poiseuille import combined as combined_mod  # noqa: E402
from benchmarks.case_poiseuille import run as case_run  # noqa: E402
from tensorsph import womersley as wm  # noqa: E402

HEIGHT = 0.1
VISCOSITY = 0.01
BODY_FORCE = 9.81
OMEGA = 13.0
OMEGA_FAST = 31.4
REL_TOL = 0.05


def _centre_row(rows: list[dict]) -> dict:
    """Row nearest to y/H = 0.5 (the centreline)."""
    return min(rows, key=lambda r: abs(r["y_over_H"] - 0.5))


def _rel_error(got: float, ref: float) -> float:
    return abs(got - ref) / abs(ref)


def extract_quantities(result: dict, combined: dict) -> dict:
    """Pull the six reference quantities out of the case-pool artifacts.

    ``got`` for each quantity is the measured value at the finest rung of the
    ladder (H/dx = 16 for R1/R2@13, H/dx = 12 for the R2@31.4 frequency rung,
    H/dx = 16 for the R3 combined steady profile).  The resolution dependence
    of every quantity is reported alongside so the convergence is visible.
    """
    # ---- R1: steady centreline u_max (constant forcing, H/dx = 16) ----
    r1_runs = {r["resolution_H_over_dx"]: r
               for r in result["constant_ladder"]["runs"]}
    r1 = r1_runs[16]
    r1_centre = _centre_row(r1["steady_rows"])
    r1_got = r1_centre["u_measured"]
    r1_ref = float(wm.steady_velocity([HEIGHT / 2], HEIGHT, BODY_FORCE,
                                      VISCOSITY)[0])
    r1_ladder = {r: _centre_row(run["steady_rows"])["u_measured"]
                 for r, run in r1_runs.items()}

    # ---- R2: Womersley centreline amplitude + phase (omega = 13, H/dx = 16) ----
    r2_runs = {r["resolution_H_over_dx"]: r for r in result["harmonic_runs"]}
    r2 = r2_runs[16]
    r2_centre = _centre_row(r2["rows"])
    r2_amp_got = r2_centre["amplitude"]
    r2_pha_got = r2_centre["phase"]
    r2_amp_ref = float(wm.amplitude([HEIGHT / 2], HEIGHT, BODY_FORCE,
                                    VISCOSITY, OMEGA)[0])
    r2_pha_ref = float(wm.phase([HEIGHT / 2], HEIGHT, BODY_FORCE,
                                VISCOSITY, OMEGA)[0])
    r2_amp_ladder = {r: _centre_row(run["rows"])["amplitude"]
                     for r, run in r2_runs.items()}
    r2_pha_ladder = {r: _centre_row(run["rows"])["phase"]
                     for r, run in r2_runs.items()}

    # ---- R2 fast: Womersley centreline at omega = 31.4 (H/dx = 12 rung) ----
    fast = result["harmonic_fast"]
    fast_centre = _centre_row(fast["rows"])
    fast_amp_got = fast_centre["amplitude"]
    fast_pha_got = fast_centre["phase"]
    fast_amp_ref = float(wm.amplitude([HEIGHT / 2], HEIGHT, BODY_FORCE,
                                      VISCOSITY, OMEGA_FAST)[0])
    fast_pha_ref = float(wm.phase([HEIGHT / 2], HEIGHT, BODY_FORCE,
                                  VISCOSITY, OMEGA_FAST)[0])

    # ---- R3: combined Couette-Poiseuille backflow u_min (H/dx = 16) ----
    r3_runs = {r["resolution_H_over_dx"]: r for r in combined["runs"]}
    r3 = r3_runs[16]
    r3_got = r3["backflow"]["u_min"]
    r3_ref = r3["backflow"]["extreme_analytic"]["u"]
    r3_ladder = {r: run["backflow"]["u_min"] for r, run in r3_runs.items()}

    # ---- R2 tolerance quantity: amplitude+phase RMS over interior rows ----
    r2_amp_rms = r2["amp_profile_rms_pct"] / 100.0
    r2_pha_rms = r2["phase_profile_rms_pct_of_quarter_turn"] / 100.0
    fast_amp_rms = fast["amp_profile_rms_pct"] / 100.0
    fast_pha_rms = fast["phase_profile_rms_pct_of_quarter_turn"] / 100.0

    return {
        "R1_steady_centreline_u_max": {
            "ref": r1_ref, "got": r1_got,
            "rel_error": _rel_error(r1_got, r1_ref),
            "ladder": r1_ladder,
        },
        "R2_centreline_amplitude_at_Wo_1.8": {
            "ref": r2_amp_ref, "got": r2_amp_got,
            "rel_error": _rel_error(r2_amp_got, r2_amp_ref),
            "ladder": r2_amp_ladder,
        },
        "R2_centreline_phase_at_Wo_1.8": {
            "ref": r2_pha_ref, "got": r2_pha_got,
            "rel_error": _rel_error(r2_pha_got, r2_pha_ref),
            "ladder": r2_pha_ladder,
        },
        "R2_centreline_amplitude_at_Wo_2.8": {
            "ref": fast_amp_ref, "got": fast_amp_got,
            "rel_error": _rel_error(fast_amp_got, fast_amp_ref),
            "rung_H_over_dx": 12,
        },
        "R2_centreline_phase_at_Wo_2.8": {
            "ref": fast_pha_ref, "got": fast_pha_got,
            "rel_error": _rel_error(fast_pha_got, fast_pha_ref),
            "rung_H_over_dx": 12,
        },
        "R3_backflow_minimum_velocity_u_min": {
            "ref": r3_ref, "got": r3_got,
            "rel_error": _rel_error(r3_got, r3_ref),
            "ladder": r3_ladder,
        },
        "R2_amplitude_and_phase_RMS_over_interior_rows_0.15_to_0.85": {
            "omega_13_amp_rms": r2_amp_rms,
            "omega_13_phase_rms_of_quarter_turn": r2_pha_rms,
            "omega_31_4_amp_rms": fast_amp_rms,
            "omega_31_4_phase_rms_of_quarter_turn": fast_pha_rms,
            "all_within_rel_tol": all(
                x <= REL_TOL for x in (r2_amp_rms, r2_pha_rms,
                                       fast_amp_rms, fast_pha_rms)),
        },
    }


def main(argv=None) -> int:
    # 1) R1 + R2 (constant + harmonic ladders, frequency rung) -- case-pool driver
    rc = case_run.main(["--resolutions", "8", "12", "16",
                        "--constant-resolutions", "8", "12", "16"])
    if rc != 0:
        print(f"[SPH-POISEUILLE-WOMERSLEY] case-pool R1/R2 driver rc={rc} "
              "(gates not all pass)", flush=True)
    # 2) R3 (combined Couette-Poiseuille) -- case-pool combined driver
    rc3 = combined_mod.main([])
    if rc3 != 0:
        print(f"[SPH-POISEUILLE-WOMERSLEY] combined driver rc={rc3} "
              "(C6 backflow gate not all pass at coarse rungs)", flush=True)

    result = json.loads(
        (REPO / "benchmarks/case_poiseuille/out/result.json").read_text())
    combined = json.loads(
        (REPO / "benchmarks/case_poiseuille/out/combined.json").read_text())

    q = extract_quantities(result, combined)
    all_pass = all(v["rel_error"] <= REL_TOL for v in q.values()
                   if isinstance(v, dict) and "rel_error" in v)
    q["tolerance_quantity_pass"] = q[
        "R2_amplitude_and_phase_RMS_over_interior_rows_0.15_to_0.85"][
        "all_within_rel_tol"]

    payload = {
        "case": "SPH-POISEUILLE-WOMERSLEY",
        "mission_id": 30047,
        "round": 1,
        "rel_tol": REL_TOL,
        "quantities": q,
        "all_reference_quantities_within_rel_tol": bool(all_pass),
        "case_pool_gates": {
            "R1_R2_all_gates_pass": bool(result["all_gates_pass"]),
            "R3_combined_all_gates_pass": bool(combined["all_gates_pass"]),
            "R3_C6_backflow_peak_5pct": combined["gates"]["C6_backflow_peak_5pct"],
        },
        "repro_cmd": "PYTHONPATH=.:src python3 "
                     "benchmarks/SPH-POISEUILLE-WOMERSLEY/run.py",
        "generated_by": "benchmarks/SPH-POISEUILLE-WOMERSLEY/run.py",
    }
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"[SPH-POISEUILLE-WOMERSLEY] wrote {HERE / 'results.json'}")
    for name, v in q.items():
        if isinstance(v, dict) and "rel_error" in v:
            print(f"[SPH-POISEUILLE-WOMERSLEY] {name:44s} "
                  f"got={v['got']:.6f} ref={v['ref']:.6f} "
                  f"rel_err={v['rel_error']*100:.2f}% "
                  f"{'PASS' if v['rel_error'] <= REL_TOL else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
