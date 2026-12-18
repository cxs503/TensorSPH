#!/usr/bin/env python3
"""Local partial verification (m31014): run the 2 coarse resolutions
(dx=0.005, dx=0.0025) of SPH-BURGERS-1D-VISCOUS and write to a separate
file (.cache/local_partial.json) so the relay results.json is untouched.
The finest resolution (dx=0.00125, ~518s) is left to the cluster job.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # .../m31014/.cache
REPO = HERE.parents[0]                            # .../m31014
BENCH = REPO / "benchmarks" / "SPH-BURGERS-1D-VISCOUS"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(REPO / "src"))

import run as R  # noqa: E402

U, NU = 1.0, 0.01
ref = {
    "u_at_shock_centre_x_0": 0.0,
    "u_at_x_0.01": float(R.tanh_profile(np.array([0.01]), U, NU)[0]),
    "u_at_x_0.02": float(R.tanh_profile(np.array([0.02]), U, NU)[0]),
    "u_at_x_0.05": float(R.tanh_profile(np.array([0.05]), U, NU)[0]),
    "shock_half_width_x_where_abs_u_0.5U": 2.0 * NU * math.atanh(0.5) / U,
}

per_res = []
for dx in [0.005, 0.0025]:
    res = R.run_burgers_periodic(dx, U, NU, 1000.0, 1e-6, 0.05, 0.4,
                                 0.05, 0.7)
    got = R.measure_quantities(res["x_grid"], res["profile"], res["px"],
                               res["vx"], dx, U, NU)
    rel_error = {}
    for q in ref:
        r, g = ref[q], got[q]
        if g is None:
            rel_error[q] = None
        elif abs(r) < 1e-12:
            rel_error[q] = float(abs(g) / U)
        else:
            rel_error[q] = float(abs(g - r) / abs(r))
    xg = np.array(res["x_grid"])
    prof = np.array(res["profile"])
    mask = (xg >= 0.0) & (xg <= 0.1)
    xl, ul = xg[mask], prof[mask]
    uref = R.tanh_profile(xl, U, NU)
    l2 = (float(np.sqrt(np.trapezoid((ul - uref) ** 2, xl)))
          / float(np.sqrt(np.trapezoid(uref ** 2, xl))))
    per_res.append({"dx": dx,
                    "run": {k: v for k, v in res.items()
                            if k not in ("x_grid", "profile", "px", "vx")},
                    "x_grid": res["x_grid"].tolist(),
                    "profile": res["profile"].tolist(),
                    "got": got, "rel_error": rel_error,
                    "l2_rel_error_0_to_0.1": l2})
    print(f"[local] dx={dx} n={res['n_particles']} steps={res['n_steps']} "
          f"t={res['t_final']:.4f} L2={l2*100:.3f}%", flush=True)

out = {"ref": ref, "per_resolution": per_res,
       "note": "local partial (2 coarse resolutions); finest on cluster"}
(HERE / "local_partial.json").write_text(json.dumps(out, indent=2))
print("wrote", HERE / "local_partial.json")
