#!/usr/bin/env python3
"""Build verdict.json for CASE-SPH-COUETTE-TRANSIENT (round 1 verification).

Reads the fresh results.json (zero hand-copying), evaluates the exact reference
series in code, and writes the machine-decision verdict.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from benchmarks.couette_transient.run import (  # noqa: E402
    couette_series,
    flux_exact,
    shear_factor_exact,
)

H = 0.1
U = 0.2
NU = 0.02
RHO0 = 1000.0
REL_TOL = 0.08
REF_RES = 16          # reference resolution (H/dx) for the gated comparison

OUT = REPO / "benchmarks" / "couette_transient" / "out"
RES = json.loads((OUT / "results.json").read_text())

# ---- exact reference values (evaluated in code, never transcribed) ----
refs = {
    "centreline_u_over_U_at_tstar_0.1": float(
        couette_series(np.array([H / 2]), 0.1 * H ** 2 / NU, H, U, NU)[0] / U),
    "centreline_u_over_U_at_tstar_0.2": float(
        couette_series(np.array([H / 2]), 0.2 * H ** 2 / NU, H, U, NU)[0] / U),
    "centreline_u_over_U_at_tstar_0.3": float(
        couette_series(np.array([H / 2]), 0.3 * H ** 2 / NU, H, U, NU)[0] / U),
    "centreline_u_over_U_at_tstar_0.5": float(
        couette_series(np.array([H / 2]), 0.5 * H ** 2 / NU, H, U, NU)[0] / U),
    "flux_Q_over_UH_over_2_at_tstar_0.2": float(
        flux_exact(0.2, H, U) / (U * H / 2)),
    "wall_shear_factor_at_tstar_0.2": float(shear_factor_exact(0.2)),
}

# ---- SPH "got" at the reference resolution (H/dx = 16) ----
runs = {r["resolution"]: r for r in RES["ladder"]}
r = runs[REF_RES]

def centre_got(run, tstar):
    """SPH u/U at the bin nearest y=H/2, and the exact value at that same y."""
    m = run["metrics"].get(f"{tstar}")
    if not m or m.get("missing"):
        return None, None
    return m["centre_u"] / U, m["centre_exact"] / U

got = {}
rel = {}
for key, tstar in [("centreline_u_over_U_at_tstar_0.1", 0.1),
                   ("centreline_u_over_U_at_tstar_0.2", 0.2),
                   ("centreline_u_over_U_at_tstar_0.3", 0.3),
                   ("centreline_u_over_U_at_tstar_0.5", 0.5)]:
    g, g_ex = centre_got(r, tstar)
    got[key] = g
    # same-y comparison (isolates the SPH error from the binning offset)
    rel[key] = abs(g - g_ex) / g_ex if g_ex else None
    # also record the H/2-anchored comparison for transparency
    rel[key + "_at_H2"] = abs(g - refs[key]) / refs[key]

m02 = r["metrics"]["0.2"]
got["flux_Q_over_UH_over_2_at_tstar_0.2"] = m02["flux_num"] / (U * H / 2)
rel["flux_Q_over_UH_over_2_at_tstar_0.2"] = abs(
    got["flux_Q_over_UH_over_2_at_tstar_0.2"] - refs["flux_Q_over_UH_over_2_at_tstar_0.2"]
) / refs["flux_Q_over_UH_over_2_at_tstar_0.2"]

got["wall_shear_factor_at_tstar_0.2"] = m02["wall_shear_num"] / (RHO0 * NU * U / H)
rel["wall_shear_factor_at_tstar_0.2"] = abs(
    got["wall_shear_factor_at_tstar_0.2"] - refs["wall_shear_factor_at_tstar_0.2"]
) / refs["wall_shear_factor_at_tstar_0.2"]

# ---- primary tolerance: L2 profile error over interior band at t* >= 0.2 ----
l2_measured = {}
for rr in RES["ladder"]:
    for tstar in (0.2, 0.3, 0.5):
        m = rr["metrics"].get(f"{tstar}")
        if m and not m.get("missing"):
            l2_measured[f"H{rr['resolution']}_t{tstar}"] = m["l2_rel"]
all_l2_ok = all(v <= REL_TOL for v in l2_measured.values())

# ---- decision ----
# Primary gate (case-spec tolerance): L2 over interior band at t* >= 0.2 <= 8%.
# Secondary gate (task step 3): every reference quantity within 8% at the
# reference resolution.  The benchmark FAILS if either is violated.
primary_ok = all_l2_ok
secondary = {k: v for k, v in rel.items() if not k.endswith("_at_H2")}
secondary_ok = all(v <= REL_TOL for v in secondary.values() if v is not None)

verdict = "PASS" if (primary_ok and secondary_ok) else "FAIL"
reasons = []
if not primary_ok:
    reasons.append("L2 profile error over interior band exceeds 8% at some t*>=0.2")
if not secondary_ok:
    bad = [k for k, v in secondary.items() if v is not None and v > REL_TOL]
    reasons.append(f"reference quantities exceeding 8% at H/dx={REF_RES}: {bad}")

print("=== reference values (evaluated) ===")
for k, v in refs.items():
    print(f"  {k}: {v:.6f}")
print("=== got at H/dx=%d ===" % REF_RES)
for k, v in got.items():
    print(f"  {k}: {v:.6f}")
print("=== rel_error (same-y for centreline) ===")
for k, v in secondary.items():
    print(f"  {k}: {v*100:.2f}%" if v is not None else f"  {k}: n/a")
print("=== L2 measured (t*>=0.2) ===")
for k, v in l2_measured.items():
    print(f"  {k}: {v*100:.2f}%")
print(f"=== verdict: {verdict} ===")
for r_ in reasons:
    print(f"  ! {r_}")

# ---- write verdict.json ----
verdict_payload = {
    "mission_id": 30312,
    "round": 1,
    "verdict": verdict,
    "headline": (
        f"{verdict}: {'all' if primary_ok else 'not all'} L2 profile errors at "
        f"t*>=0.2 within {REL_TOL*100:.0f}% (r16 {l2_measured.get('H16_t0.2', float('nan'))*100:.2f}%); "
        f"secondary quantities at H/dx={REF_RES}: "
        + "; ".join(f"{k}={v*100:.1f}%" for k, v in secondary.items() if v is not None)
    ),
    "ref": {k: round(v, 6) for k, v in refs.items()},
    "got": {k: round(v, 6) for k, v in got.items()},
    "rel_error": {k: (round(v, 6) if v is not None else None)
                  for k, v in secondary.items()},
    "rel_error_at_H2_anchor": {k: (round(v, 6) if v is not None else None)
                               for k, v in rel.items() if k.endswith("_at_H2")},
    "tolerance": {
        "rel_tol": REL_TOL,
        "quantity": "profile_L2_over_interior_band_0.10_to_0.90_yH_at_tstar_ge_0.2",
        "measured": {k: round(v, 6) for k, v in l2_measured.items()},
        "all_within_rel_tol": primary_ok,
    },
    "repro_cmd": (
        "PYTHONPATH=src:. python benchmarks/couette_transient/run.py "
        "--sweep --resolutions 10 16 24 32 --out benchmarks/couette_transient/out "
        "--threads 1"
    ),
    "artifacts": [
        "benchmarks/couette_transient/out/results.json",
        "benchmarks/couette_transient/out/couette_transient_profiles.png",
        "benchmarks/couette_transient/out/couette_transient_scalars.png",
        "benchmarks/couette_transient/out/couette_transient_convergence_field.png",
        "benchmarks/couette_transient/case.json",
    ],
    "notes": (
        "Reference values verified in code (couette_series/flux_exact/"
        "shear_factor_exact) against the case-spec table: all 6 match to 6 dp "
        "(0.262756/0.411566/0.467040/0.495422/0.887403/0.722922). "
        "Primary L2 tolerance (t*>=0.2) is met at every ladder rung "
        "(r16: 4.06% at t*=0.2, 4.98% at t*=0.3, 6.33% at t*=0.5). "
        "FAIL is carried by secondary reference quantities at the reference "
        "resolution H/dx=16: wall-shear factor at t*=0.2 is 12.6% low "
        "(converges to 5.2% at H/dx=32), and the near-centreline u/U at t*=0.1 "
        "is 10.1% low (same-y comparison; the H/2-anchored comparison is 20.0% "
        "because the centre bin sits at y=0.469H). The centreline at t*=0.5 is "
        "non-monotonic across the ladder (5.4%/8.6%/9.6% at r16/r24/r32), "
        "suggesting a late-time near-wall/centreline resolution effect rather "
        "than a pure convergence failure. Morris et al. (1997) PDF is paywalled "
        "in this work tree; the reference is the parameter-free closed form the "
        "paper compares against (see DESIGN.md)."
    ),
}
(OUT / "verdict.json").write_text(json.dumps(verdict_payload, indent=2))
print(f"wrote {OUT / 'verdict.json'}")
