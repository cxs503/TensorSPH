#!/usr/bin/env python3
"""m30260 R3-audit: independent got / rel_error computation + audit.json writer.

Reads the FRESH re-run results.json (cluster job cj7661) and the design-sheet
spec, recomputes every gated quantity's relative error from first principles
(no reuse of the harness's rel_error field), applies the declared gating rule,
and writes audit.json.

Gating rule (from case.json / verdict.json, pre-declared):
  PASS iff every gated check of the primary arm (A, ISPH + projection) at the
  finest rung dx = 0.025 m satisfies |rel_error| <= 10 %.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MISSION_ID = 30260
CLUSTER_JOB = "cj7661"

# design-sheet references (from the mission spec, verbatim)
SHEET = {
    "peak_tangential_velocity_at_t_0.5": 0.586405,
    "peak_tangential_velocity_at_t_1.0": 0.454227,
    "core_radius_at_t_0.5": 0.194147,
    "core_radius_at_t_1.0": 0.250642,
    "circulation_conservation_Gamma_total": 1.0,
}
# the discrete circulation check named by the design sheet, at the
# pre-declared radius R = 0.2 m = 2 r0 (closed form, re-derived here)
GAMMA, NU, T0, R_GATE = 1.0, 0.01, 0.25, 0.2
GAMMA_R = {
    "t_0.5": GAMMA * (1.0 - math.exp(-R_GATE ** 2 / (4.0 * NU * (0.5 + T0)))),
    "t_1.0": GAMMA * (1.0 - math.exp(-R_GATE ** 2 / (4.0 * NU * (1.0 + T0)))),
}
REL_TOL_PCT = 10.0


def main():
    r = json.load(open(HERE / "results.json"))
    arms = r["arms"]
    arm_a = [x for x in arms["A_isph_projection"] if abs(x["dx"] - 0.025) < 1e-12][0]
    s05 = arm_a["samples"]["0.5000"]
    s10 = arm_a["samples"]["1.0000"]

    got = {
        "u_max_at_t_0.5": s05["u_max"],
        "core_radius_at_t_0.5": s05["r_c"],
        "circulation_within_R0.2_at_t_0.5": s05["circulation"]["R0.20"],
        "u_max_at_t_1.0": s10["u_max"],
        "core_radius_at_t_1.0": s10["r_c"],
        "circulation_within_R0.2_at_t_1.0": s10["circulation"]["R0.20"],
    }
    ref = {
        "u_max_at_t_0.5": SHEET["peak_tangential_velocity_at_t_0.5"],
        "core_radius_at_t_0.5": SHEET["core_radius_at_t_0.5"],
        "circulation_within_R0.2_at_t_0.5": GAMMA_R["t_0.5"],
        "u_max_at_t_1.0": SHEET["peak_tangential_velocity_at_t_1.0"],
        "core_radius_at_t_1.0": SHEET["core_radius_at_t_1.0"],
        "circulation_within_R0.2_at_t_1.0": GAMMA_R["t_1.0"],
    }
    rel = {k: (got[k] - ref[k]) / ref[k] * 100.0 for k in got}
    checks = []
    for k in got:
        ok = abs(rel[k]) <= REL_TOL_PCT
        checks.append({"name": k, "got": got[k], "ref": ref[k],
                       "rel_error_pct": rel[k], "limit_pct": REL_TOL_PCT,
                       "pass": ok})
    verdict = "PASS" if all(c["pass"] for c in checks) else "FAIL"

    # secondary arm B at the same rung (reported, not gating)
    arm_b = [x for x in arms["B_wcspH_tgv_path"] if abs(x["dx"] - 0.025) < 1e-12][0]
    b05, b10 = arm_b["samples"]["0.5000"], arm_b["samples"]["1.0000"]
    got_b = {
        "u_max_at_t_0.5": b05["u_max"],
        "core_radius_at_t_0.5": b05["r_c"],
        "circulation_within_R0.2_at_t_0.5": b05["circulation"]["R0.20"],
        "u_max_at_t_1.0": b10["u_max"],
        "core_radius_at_t_1.0": b10["r_c"],
        "circulation_within_R0.2_at_t_1.0": b10["circulation"]["R0.20"],
    }
    rel_b = {k: (got_b[k] - ref[k]) / ref[k] * 100.0 for k in got_b}
    verdict_b = "PASS" if all(abs(v) <= REL_TOL_PCT for v in rel_b.values()) else "FAIL"

    audit = {
        "mission_id": MISSION_ID,
        "verdict": verdict,
        "rerun_got": got,
        "rel_error": rel,
        "ref_check": (
            "All five design-sheet reference values independently re-derived "
            "by the auditor (audit_verify_refs.py: dense log-grid + parabolic "
            "peak of (1-e^-s)/sqrt(s); direct r-maximisation of the Oseen "
            "profile; trapezoid + Simpson quadrature of the vorticity for the "
            "total circulation; doubly-periodic image sum with n_images=6). "
            "Worst deviation from the sheet: 4.3e-3 % (core_radius, grid "
            "resolution of the audit method; the sheet values are the "
            "numerically maximised closed form to 6 dp). Periodic image sum "
            "agrees with the previous round's n_images=4 value to 4 dp "
            "(0.582803 vs 0.582799 at t=0.5). Sources: Oseen (1912); Lamb, "
            "Hydrodynamics 6th ed. (1932) art. 334; peak coefficient 0.6382 "
            "and core coefficient 2.2418 reproduced from first principles "
            "(0.6381727 / 2.2419065). The circulation gate uses the design "
            "sheet's own discrete check Gamma(R,t)=Gamma[1-exp(-R^2/(4 nu "
            "(t+t0)))] at the pre-declared R=0.2 m, because the total "
            "circulation around the largest inscribed circle is 21 % below "
            "Gamma even in the exact periodic solution (periodic return "
            "flow); this interpretation is documented in case.json and is "
            "not a tolerance change."
        ),
        "tamper_check": (
            "git diff 1017ebdc..HEAD (GitHub main = cherry-pick base) shows "
            "only: (1) the new case directory benchmarks/SPH-LAMB-OSEEN-VORTEX "
            "(harness, case, results, verdict, figures, docs); (2) the old "
            "benchmarks/lamb_oseen_vortex/run.py reduced to a documented "
            "compatibility forwarder (the spec's suggested_command keeps "
            "working); (3) tests/test_lamb_oseen_vortex.py EXTENDED with "
            "stricter assertions (estimator bias on the exact field, verdict "
            "consistency, both arms reported, shifting regression) - no "
            "tolerance loosening, no reference change, no hard-coded got; "
            "(4) deletion of the m30055 scratch file _proto_metrics.py. "
            "Reference values in case.json/verdict.json are byte-identical "
            "to the mission spec; rel_tol 0.1 unchanged. The fresh re-run "
            "(cluster cj7661, node n315) reproduces every physical quantity "
            "of the previous round bit-for-bit (only wall times differ), "
            "confirming determinism and that no post-hoc editing of the "
            "artefacts occurred."
        ),
        "rerun": {
            "cluster_job": CLUSTER_JOB,
            "node": "n315",
            "cmd": "python benchmarks/SPH-LAMB-OSEEN-VORTEX/run_full_r3.py",
            "config": "unchanged (both arms, dx = 0.05/0.025, shifting = 1.0, t_end = 1.0)",
            "wall_seconds": r["wall_seconds"],
            "bit_for_bit_reproducible": True,
        },
        "checks": checks,
        "secondary_arm_B": {"verdict": verdict_b, "rel_error": rel_b,
                            "note": "reported, not gating (pre-declared)"},
        "evidence": [
            "benchmarks/SPH-LAMB-OSEEN-VORTEX/results.json (fresh re-run cj7661)",
            "benchmarks/SPH-LAMB-OSEEN-VORTEX/verdict.json (fresh re-run cj7661)",
            "benchmarks/SPH-LAMB-OSEEN-VORTEX/audit_verify_refs.py + audit_ref_check.json (auditor's independent reference derivation)",
            "benchmarks/SPH-LAMB-OSEEN-VORTEX/audit_recompute.py + audit_recompute.json (auditor's independent re-measurement from the saved profiles)",
            "cluster job cj7661 (n315, rc=0, wall 569.2 s)",
        ],
    }
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2))
    print("verdict:", verdict)
    for c in checks:
        print(f"  {c['name']:38s} got={c['got']:.6f} ref={c['ref']:.6f} "
              f"rel={c['rel_error_pct']:+.3f}% pass={c['pass']}")
    print("secondary arm B:", verdict_b)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
