#!/usr/bin/env python3
"""m32171 R1 audit: INDEPENDENT re-measurement of the modal frequency.

Runs the SAME solver (tensorsph.acoustics.resonance_2d) locally for the two
L/dx=40 cases (each ~1 min wall, well under the 10-min local budget) and
measures the modal frequency with THREE independent estimators:

  M1  FFT peak of the density mode P_mn(t)
  M2  zero-crossing spacing of P_mn(t)
  M3  non-linear least-squares fit A cos(omega t + phi)  (the benchmark's
      own method, re-implemented here from the raw snapshots, not imported)

The simulation is deterministic (regular lattice, no RNG), so the local
trajectory must reproduce the cluster re-run bit-for-bit; agreement of the
measured frequency with the cluster re-run's f_got to ~1e-6 proves the
re-run is genuine and reproducible.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/root/tp-agent/work/m32171")
sys.path.insert(0, str(REPO / "src"))

from tensorsph.acoustics.resonance_2d import (  # noqa: E402
    Resonance2DConfig,
    run_resonance_2d,
)

RHO0, GAMMA, MA, H_FACTOR, CFL, T_END, N_OUT = 1000.0, 7.0, 5e-4, 1.3, 0.2, 0.2, 201


def measure_independent(snapshots, cfg):
    m, n = cfg.mode
    times = np.array([s["t"] for s in snapshots])
    x = np.array([s["x"] for s in snapshots])
    rho = np.array([s["rho"] for s in snapshots])
    phase_arg = 2.0 * math.pi * (m * x[:, :, 0] + n * x[:, :, 1]) / cfg.L
    P = np.real(np.sum((rho - cfg.rho0) * np.exp(-1j * phase_arg), axis=1))

    # M1: FFT peak
    dt = times[1] - times[0]
    from numpy.fft import rfft, rfftfreq
    spec = np.abs(rfft(P - P.mean()))
    freqs = rfftfreq(len(P), dt)
    f_fft = float(freqs[np.argmax(spec[1:]) + 1])

    # M2: zero-crossing spacing (linear fit of crossing index vs time)
    sign = np.sign(P)
    sign[sign == 0] = 1
    cross = np.where(np.diff(sign) != 0)[0]
    k = np.arange(len(cross))
    tc = times[cross + 1]
    coef, *_ = np.linalg.lstsq(np.vstack([np.ones_like(k), k]).T, tc, rcond=None)
    half_period = float(coef[1])
    f_zc = float(1.0 / (2.0 * half_period)) if half_period > 0 else None

    # M3: least-squares cosine fit (re-implemented, initial guess from M2)
    from scipy.optimize import least_squares
    def resid(p):
        A, w, ph = p
        return A * np.cos(w * times + ph) - P
    p0 = [float(np.max(np.abs(P))), 2.0 * math.pi * f_zc, 0.0]
    sol = least_squares(resid, p0, method="lm")
    f_ls = float(sol.x[1] / (2.0 * math.pi))

    return {"f_fft_Hz": f_fft, "f_zero_cross_Hz": f_zc, "f_least_squares_Hz": f_ls,
            "n_crossings": int(len(cross)), "dt": float(dt),
            "n_snapshots": int(len(times))}


import os
mode = tuple(int(v) for v in os.environ["MODE"].split(","))
out = {"cases": []}
for mode in [mode]:
    cfg = Resonance2DConfig(n_side=40, L=1.0, rho0=RHO0, c0=20.0, gamma=GAMMA,
                            Ma=MA, mode=mode, t_end=T_END, h_factor=H_FACTOR,
                            cfl=CFL, n_out=N_OUT)
    t0 = time.time()
    res = run_resonance_2d(cfg)
    meas = measure_independent(res["snapshots"], cfg)
    f_ref = 20.0 * math.sqrt(mode[0] ** 2 + mode[1] ** 2) / 1.0
    meas["mode"] = list(mode)
    meas["f_ref_Hz"] = f_ref
    meas["rel_error_ls"] = abs(meas["f_least_squares_Hz"] - f_ref) / f_ref
    meas["rel_error_fft"] = abs(meas["f_fft_Hz"] - f_ref) / f_ref
    meas["steps"] = res["diagnostics"]["steps"]
    meas["dt"] = res["diagnostics"]["dt"]
    meas["wall_s"] = round(time.time() - t0, 1)
    meas["density_mean_drift_rel"] = res["diagnostics"]["density_mean_drift_rel"]
    out["cases"].append(meas)
    print(json.dumps(meas, indent=1))

with open(REPO / "docs/m32171/independent_measurement.json", "w") as f:
    json.dump(out, f, indent=2)
print("saved docs/m32171/independent_measurement.json")
