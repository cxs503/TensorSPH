#!/usr/bin/env python3
"""m30331 independent re-verification of SPH-STOKES-FIRST-PROBLEM.

This script is written by the *independent reviewer* (mission 30331) and
deliberately shares NO code with run.py.  It:

  1. Recomputes every reference value from first principles using
     ``scipy.special.erfc`` (a different library path than run.py's
     ``math.erf``-based ``_erf``), and compares against the case.json refs.
  2. Recomputes the gated quantity (boundary-layer L2 over 0..2*delta) and the
     point probes and the wall shear directly from the *raw* binned profile in
     ``out/ladder.json`` (the fresh m30331 rerun artifact), using an
     independent trapezoidal L2 norm and linear interpolation.
  3. Emits ``audit_independent.json`` with every number, so the audit trail is
     machine-checkable and nothing is hand-typed.

Nothing here imports from run.py or the tensorsph package.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.special import erfc as _erfc  # independent of run.py's math.erf path

HERE = Path(__file__).resolve().parent
LADDER = json.loads((HERE / "out" / "ladder.json").read_text())
CASE = json.loads((HERE / "case.json").read_text())

# --- case constants (from the predeclared spec, case.json) -----------------
U = 0.2          # m/s
NU = 0.02        # m^2/s
RHO = 1000.0     # kg/m^3
H = 0.2          # m
T = 0.1          # s  (measurement time)
REL_TOL = 0.05
GATE = "profile_L2_over_boundary_layer_0_to_2_delta"


def delta(t: float) -> float:
    return 2.0 * math.sqrt(NU * t)


def u_exact(y, t: float) -> np.ndarray:
    """u(y,t) = U erfc(y/(2 sqrt(nu t))) via scipy erfc (independent path)."""
    y = np.asarray(y, dtype=np.float64)
    return U * _erfc(y / (2.0 * math.sqrt(NU * t)))


def tau_w_exact(t: float) -> float:
    return RHO * U * math.sqrt(NU / (math.pi * t))


# --------------------------------------------------------------------------- #
# 1. Independent reference values
# --------------------------------------------------------------------------- #
d = delta(T)
ref_independent = {
    "u_over_U_at_y_eq_delta_over_2": float(_erfc(0.5)),
    "u_over_U_at_y_eq_delta": float(_erfc(1.0)),
    "u_over_U_at_y_eq_2_delta": float(_erfc(2.0)),
    "wall_shear_tau_w": tau_w_exact(T),
}
ref_case = {q["quantity"]: q["value"] for q in CASE["ref"]}
ref_check = {}
for k, v in ref_independent.items():
    cv = ref_case[k]
    ref_check[k] = {
        "case_json": cv,
        "independent": v,
        "abs_diff": abs(v - cv),
        "rel_diff": abs(v - cv) / abs(cv),
        "match": abs(v - cv) <= max(1e-4, 5e-4 * abs(cv)),
    }

# --------------------------------------------------------------------------- #
# 2. Independent recomputation of the gated quantity + probes + shear
# --------------------------------------------------------------------------- #
def interp(y_grid, u_grid, yy):
    """Independent linear interpolation onto a probe ordinate."""
    if yy <= y_grid[0]:
        return float(u_grid[0])
    if yy >= y_grid[-1]:
        return float(u_grid[-1])
    k = int(np.searchsorted(y_grid, yy))
    return float(u_grid[k - 1] + (u_grid[k] - u_grid[k - 1])
                 * (yy - y_grid[k - 1]) / (y_grid[k] - y_grid[k - 1]))


rungs = []
for r in LADDER:
    prof = r["profile"]
    y = np.array([p["y"] for p in prof], dtype=np.float64)
    u = np.array([p["u_mean"] for p in prof], dtype=np.float64)
    t = r["metrics"]["t"]
    dd = delta(t)

    # Gated quantity: L2 over the boundary layer 0 .. 2*delta.
    # Independent trapezoidal norm: ||f||_2 = sqrt(int f^2 dy) via trapz.
    bl = y <= 2.0 * dd
    yb, ub = y[bl], u[bl]
    ue = u_exact(yb, t)
    num = math.sqrt(float(np.trapezoid((ub - ue) ** 2, yb)))
    den = math.sqrt(float(np.trapezoid(ue ** 2, yb)))
    l2_rel = num / den

    # Point probes (independent interpolation).
    probes = {
        "u_over_U_at_y_eq_delta_over_2": dd / 2.0,
        "u_over_U_at_y_eq_delta": dd,
        "u_over_U_at_y_eq_2_delta": 2.0 * dd,
    }
    probe_got = {k: interp(y, u, yy) / U for k, yy in probes.items()}
    probe_ref = {k: float(_erfc(yy / dd)) for k, yy in probes.items()}
    probe_rel = {k: abs(probe_got[k] - probe_ref[k]) / probe_ref[k]
                 for k in probes}

    # Wall shear: secant of the two lowest fluid rows (magnitude).
    tau_num = RHO * NU * abs((u[1] - u[0]) / (y[1] - y[0]))
    tau_ref = tau_w_exact(t)

    rungs.append({
        "H_over_dx": r["geometry"]["H_over_dx"],
        "dx": r["geometry"]["dx"],
        "t": t,
        "delta": dd,
        "l2_rel_independent": l2_rel,
        "l2_rel_runpy": r["metrics"]["l2_rel"],
        "l2_rel_match": abs(l2_rel - r["metrics"]["l2_rel"]) < 1e-3,
        "probe_got": probe_got,
        "probe_ref": probe_ref,
        "probe_rel_error": probe_rel,
        "wall_shear_num": tau_num,
        "wall_shear_exact": tau_ref,
        "wall_shear_rel": tau_num / tau_ref - 1.0,
    })

finest = max(rungs, key=lambda x: x["H_over_dx"])
gate_pass = all(x["l2_rel_independent"] < REL_TOL for x in rungs)

out = {
    "mission_id": 30331,
    "role": "independent_reviewer",
    "reference_check": {
        "delta_at_t": d,
        "H_over_delta": H / d,
        "erfc_H_over_delta": float(_erfc(H / d)),
        "values": ref_check,
        "all_match": all(v["match"] for v in ref_check.values()),
    },
    "rungs": rungs,
    "finest_rung": finest["H_over_dx"],
    "gate": {
        "quantity": GATE,
        "rel_tol": REL_TOL,
        "l2_independent": {x["H_over_dx"]: x["l2_rel_independent"] for x in rungs},
        "all_within_rel_tol": gate_pass,
    },
    "verdict": "PASS" if gate_pass else "FAIL",
}
(HERE / "audit_independent.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
