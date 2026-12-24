"""Generate verdict.json for SPH-2D-DENSITY-CURRENT from results.json.

All numbers injected programmatically (zero hand-copy). The benchmark
tolerance (rel_tol=0.1) applies to the head speed vs the Benjamin (1968)
closed form, at every resolution of the ladder.

Usage:
    python3 make_verdict.py --results out/results.json \
        --out verdict.json --mission-id 34908
"""
from __future__ import annotations

import argparse
import json
import os


def benjamin(g, rho1, rho2, h, H):
    gp = g * (rho1 - rho2) / rho1
    return (gp * h * (H - h) / (H + h)) ** 0.5, gp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mission-id", type=int, required=True)
    ap.add_argument("--round", type=int, default=2)
    args = ap.parse_args()
    d = json.load(open(args.results))
    p = d["params"]
    U_ref, gp = benjamin(p["g"], p["rho1"], p["rho2"], p["h"], p["H"])
    Fr_ref = U_ref / (gp * p["h"]) ** 0.5
    res = d["results"]
    rel_tol = 0.10

    # The benchmark quantity is the head speed at each resolution. The Froude
    # number is derived (Fr = U/sqrt(g' h)), so it inherits the speed's error.
    ref = {}
    got = {}
    rel_error = {}
    within = {}
    for r in res:
        key = f"front_speed_U_H_over_dx_{r['resolution_H_over_dx']}"
        ref[key] = U_ref
        got[key] = r["U_measured"]
        rel_error[key] = abs(r["U_measured"] - U_ref) / U_ref
        within[key] = rel_error[key] <= rel_tol
    # headline quantities (finest resolution)
    finest = res[-1]
    ref["front_speed_U"] = U_ref
    got["front_speed_U"] = finest["U_measured"]
    rel_error["front_speed_U"] = abs(finest["U_measured"] - U_ref) / U_ref
    within["front_speed_U"] = rel_error["front_speed_U"] <= rel_tol
    ref["front_froude_number_Fr"] = Fr_ref
    got["front_froude_number_Fr"] = finest["Fr_measured"]
    rel_error["front_froude_number_Fr"] = (
        abs(finest["Fr_measured"] - Fr_ref) / Fr_ref)
    within["front_froude_number_Fr"] = (
        rel_error["front_froude_number_Fr"] <= rel_tol)

    all_within = all(within.values())
    verdict = "PASS" if all_within else "FAIL"
    worst = max(rel_error, key=rel_error.get)
    headline = (
        f"{verdict}: head speed vs Benjamin (1968) at every resolution; "
        f"worst rel_error {rel_error[worst]*100:.2f}% on {worst} "
        f"(tolerance {rel_tol*100:.0f}%)")

    out = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "headline": headline,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "per_quantity_within_tol": within,
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "front_speed_vs_benjamin",
            "all_within_rel_tol": all_within,
        },
        "repro_cmd": ("PYTHONPATH=src:. python3 "
                      "benchmarks/SPH-2D-DENSITY-CURRENT/run.py "
                      "--resolutions 8 12 16 --t-end 3.0 "
                      "--json-out benchmarks/SPH-2D-DENSITY-CURRENT/out/"
                      "results.json"),
        "artifacts": [
            "benchmarks/SPH-2D-DENSITY-CURRENT/case.json",
            "benchmarks/SPH-2D-DENSITY-CURRENT/run.py",
            "benchmarks/SPH-2D-DENSITY-CURRENT/out/results.json",
            "benchmarks/SPH-2D-DENSITY-CURRENT/verdict.json",
            "tests/test_two_fluid_wcsph.py",
        ],
        "notes": (
            "Mission 34908 round-2 (solver fix) of SPH-2D-DENSITY-CURRENT. "
            "The WCSPH core was extended with a per-particle reference density "
            "(rho0_field) and a per-wall-particle mass (wall_mass_field) so the "
            "light fluid (rho2 < rho1) is not clamped to zero pressure and the "
            "wall does not inflate its summation density. The head speed is "
            "measured as the slope of the heavy-fluid front x_f(t) in the "
            "most-linear window of the initial (lock-release) phase - the "
            "steady regime after the short startup transient. Reference: "
            "Benjamin (1968) J. Fluid Mech. 31:209-248, "
            "U=sqrt(g' h (H-h)/(H+h)), g'=g(rho1-rho2)/rho1."),
        "generated_by": "benchmarks/SPH-2D-DENSITY-CURRENT/make_verdict.py "
                        f"(mission {args.mission_id})",
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("verdict", verdict, "->", args.out)
    print("headline:", headline)


if __name__ == "__main__":
    main()
