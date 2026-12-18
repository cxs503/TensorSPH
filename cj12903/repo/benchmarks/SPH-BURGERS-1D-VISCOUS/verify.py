#!/usr/bin/env python3
"""Independent re-verification of SPH-BURGERS-1D-VISCOUS results (m31014, R3).

Recomputes, from scratch and with zero hand-copied numbers:
  1. the exact tanh reference values (closed form, Burgers 1948 / Whitham 1974);
  2. per-quantity relative errors from results.json;
  3. the L2 relative error over [0, 0.1] from the stored profile;
  4. the PASS/FAIL decision against rel_tol = 0.05.

Exit status: 0 = PASS, 1 = FAIL, 2 = results.json missing/invalid.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REL_TOL = 0.05
U, NU = 1.0, 0.01


def tanh_profile(x: np.ndarray) -> np.ndarray:
    return -U * np.tanh(U * x / (2.0 * NU))


def main() -> int:
    rp = HERE / "results.json"
    if not rp.exists():
        print("results.json missing", file=sys.stderr)
        return 2
    res = json.loads(rp.read_text())

    ref = {
        "u_at_shock_centre_x_0": 0.0,
        "u_at_x_0.01": float(tanh_profile(np.array([0.01]))[0]),
        "u_at_x_0.02": float(tanh_profile(np.array([0.02]))[0]),
        "u_at_x_0.05": float(tanh_profile(np.array([0.05]))[0]),
        "shock_half_width_x_where_abs_u_0.5U": 2.0 * NU * math.atanh(0.5) / U,
    }
    # cross-check the ref block stored in results.json
    stored_ref = res["ref"]
    for q, v in ref.items():
        if abs(stored_ref[q] - v) > 1e-9 * max(1.0, abs(v)):
            print(f"REF MISMATCH {q}: stored={stored_ref[q]} recomputed={v}")
            return 2

    all_pass = True
    worst = (0.0, None, None)
    for pr in res["per_resolution"]:
        dx = pr["dx"]
        print(f"--- dx = {dx} ---")
        for q, rv in ref.items():
            g = pr["got"][q]
            if g is None:
                err = None
            elif abs(rv) < 1e-12:
                err = abs(g) / U
            else:
                err = abs(g - rv) / abs(rv)
            ok = err is not None and err <= REL_TOL
            all_pass &= ok
            if err is not None and err * 100 > worst[0]:
                worst = (err * 100, q, dx)
            print(f"  {q:42s} ref={rv:+.6f} got={g:+.6f} "
                  f"rel_err={err * 100 if err is not None else float('nan'):6.3f}% "
                  f"{'OK ' if ok else 'FAIL'}")
        # independent L2 over [0, 0.1] from the stored profile
        xl = np.array(pr["x_grid"])
        ul = np.array(pr["profile"])
        m = (xl >= 0.0) & (xl <= 0.1)
        xl, ul = xl[m], ul[m]
        uref = tanh_profile(xl)
        l2 = (float(np.sqrt(np.trapezoid((ul - uref) ** 2, xl)))
              / float(np.sqrt(np.trapezoid(uref ** 2, xl))))
        stored_l2 = pr["l2_rel_error_0_to_0.1"]
        l2_ok = abs(l2 - stored_l2) < 1e-9 + 1e-3 * stored_l2
        print(f"  {'profile_L2_rel_error_[0,0.1]':42s} "
              f"recomputed={l2 * 100:.4f}% stored={stored_l2 * 100:.4f}% "
              f"{'OK ' if l2_ok else 'MISMATCH'}")
        all_pass &= l2_ok

    verdict = "PASS" if all_pass else "FAIL"
    print(f"\nVERDICT: {verdict}  (worst {worst[0]:.2f}% on {worst[1]} @ dx={worst[2]})")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
