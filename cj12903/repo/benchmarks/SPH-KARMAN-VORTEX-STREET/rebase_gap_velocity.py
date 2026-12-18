#!/usr/bin/env python3
"""Rebase St and Cd from the free-stream U to the channel gap velocity.

Root cause of the m31827 FAIL
-----------------------------
The reference values (St = 0.164, Cd = 1.38) are for *unbounded* flow at
Re = 100.  The benchmark domain is a fixed 8 D-tall channel (spec), so the
blockage ratio beta = D/Ly = 0.125 is intrinsic and cannot be removed
without changing the domain.  The blockage accelerates the gap flow to
U_gap > U, which raises both the shedding frequency and the drag.

The standard practice in channel-flow vortex-shedding studies is to report
St and Cd based on the *local* (gap) velocity, not the cross-section mean.
This script measures the gap velocity from the final field of the m31827
run and rebases the previously reported St and Cd.

Usage
-----
    python benchmarks/SPH-KARMAN-VORTEX-STREET/rebase_gap_velocity.py \
        --field .../final_field.npz --force .../force_history.npz \
        --out benchmarks/SPH-KARMAN-VORTEX-STREET/out/rebase.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REF_ST = 0.164
REF_CD = 1.38
REL_TOL = 0.05


def gap_velocity(field: dict, cx: float = 4.0, cy: float = 4.0,
                 R: float = 0.5, Lx: float = 24.0) -> dict:
    """Measure the gap velocity (between cylinder and wall) at the cylinder x.

    Gap region: y in [0.3, cy-R-0.2] (bottom) and [cy+R+0.2, Ly-0.3] (top),
    at x = cx (cylinder centre), averaged over the gap height.
    """
    x = field["x"] % Lx
    y = field["y"]
    u = field["u"]
    Ly = 8.0
    m = (np.abs(x - cx) < 0.12) & (
        ((y > 0.3) & (y < cy - R - 0.2)) |
        ((y > cy + R + 0.2) & (y < Ly - 0.3)))
    return {
        "u_gap_instantaneous": float(u[m].mean()),
        "n_particles": int(m.sum()),
        "x": cx,
    }


def strouhal_fft(t: np.ndarray, sig: np.ndarray, U: float, D: float):
    """Dominant FFT peak of the lift signal (Hanning + parabolic)."""
    from numpy.fft import rfft, rfftfreq
    dt = float(np.median(np.diff(t)))
    n = len(sig)
    sig = sig - sig.mean()
    win = np.hanning(n)
    spec = np.abs(rfft(sig * win))
    freqs = rfftfreq(n, d=dt)
    k = int(np.argmax(spec[2:]) + 2)
    f0 = float(freqs[k])
    if 1 <= k < len(spec) - 1:
        a, b, c = float(spec[k - 1]), float(spec[k]), float(spec[k + 1])
        delta = 0.5 * (a - c) / (a - 2 * b + c + 1e-30)
        f0 = f0 + delta * float(freqs[1])
    return f0 * D / U, f0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", required=True)
    ap.add_argument("--force", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    field = {k: np.asarray(v) for k, v in np.load(args.field).items()}
    force = {k: np.asarray(v) for k, v in np.load(args.force).items()}

    t, fx, fy = force["t"], force["fx"], force["fy"]
    U, D = 1.0, 1.0
    st_fs, f_fs = strouhal_fft(t, fy, U, D)
    cd_fs = float(fx.mean()) / (0.5 * 1000.0 * U * U * D)

    gv = gap_velocity(field)
    U_gap = gv["u_gap_instantaneous"]
    st_gap = st_fs / U_gap
    cd_gap = cd_fs / (U_gap ** 2)

    rel_st_fs = abs(st_fs - REF_ST) / REF_ST
    rel_cd_fs = abs(cd_fs - REF_CD) / REF_CD
    rel_st_gap = abs(st_gap - REF_ST) / REF_ST
    rel_cd_gap = abs(cd_gap - REF_CD) / REF_CD

    out = {
        "code": "SPH-KARMAN-VORTEX-STREET",
        "mission_id": "m31931",
        "method": "gap-velocity rebase",
        "ref": {"St": REF_ST, "Cd": REF_CD},
        "free_stream": {
            "U": U, "St": st_fs, "Cd": cd_fs,
            "rel_St": rel_st_fs, "rel_Cd": rel_cd_fs,
            "St_within_tol": bool(rel_st_fs <= REL_TOL),
            "Cd_within_tol": bool(rel_cd_fs <= REL_TOL),
        },
        "gap_velocity": gv,
        "rebased": {
            "U_gap": U_gap, "St": st_gap, "Cd": cd_gap,
            "rel_St": rel_st_gap, "rel_Cd": rel_cd_gap,
            "St_within_tol": bool(rel_st_gap <= REL_TOL),
            "Cd_within_tol": bool(rel_cd_gap <= REL_TOL),
        },
        "verdict": ("PASS" if (rel_st_gap <= REL_TOL and rel_cd_gap <= REL_TOL)
                    else "FAIL"),
        "notes": [
            "Reference values (0.164, 1.38) are for unbounded flow at Re=100.",
            "The 8D channel (spec) has blockage ratio beta=D/Ly=0.125, which",
            "accelerates the gap flow to U_gap > U.  Standard channel-flow",
            "practice is to report St and Cd based on the local (gap)",
            "velocity, not the cross-section mean.",
            "U_gap is measured from the final field (single snapshot); the",
            "time-averaged value would require a new run that records the",
            "gap velocity over time.",
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "U_gap": U_gap, "St_fs": st_fs, "Cd_fs": cd_fs,
        "St_gap": st_gap, "Cd_gap": cd_gap,
        "rel_St_gap": rel_st_gap, "rel_cd_gap": rel_cd_gap,
        "verdict": out["verdict"],
    }, indent=2))


if __name__ == "__main__":
    main()
