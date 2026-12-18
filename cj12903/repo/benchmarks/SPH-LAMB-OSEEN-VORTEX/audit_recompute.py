#!/usr/bin/env python3
"""m30260 R3-audit: INDEPENDENT recomputation of the measured (got) quantities.

Reads a benchmark results.json (any round) and, for every arm/dx/sample time,
recomputes the gated quantities from the *saved raw azimuthal profile*
(profile_grid / profile_values) with methods deliberately different from the
harness:

  * peak: least-squares quadratic fit over a +/-3 grid-point window around the
    argmax (the harness uses a 3-point formula at the argmax);
  * kernel-smoothing bias correction: the same physics (subtract
    0.5 * u'' * sigma_W^2) but sigma_W^2 recomputed here from the 1-D cubic
    spline kernel moments (the harness computes it on its own grid);
  * circulation at R: cubic (Catmull-Rom) interpolation of the profile at R
    (the harness uses the nearest grid point, dr = 0.0125 m).

Writes audit_recompute.json.  Exit 0 iff every independently recomputed
quantity agrees with the harness's measured value to < 0.15 % relative
(the difference is pure estimator-method noise on a smooth profile).
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cubic_spline_1d(x, h):
    """Standard SPH cubic spline (M4) in 1-D, q = |x|/h. x: list of floats."""
    out = []
    for xi in x:
        qi = abs(xi) / h
        if qi <= 1.0:
            out.append((10.0 / 7.0) * (1.0 - 1.5 * qi * qi + 0.75 * qi ** 3))
        elif qi <= 2.0:
            t = 2.0 - qi
            out.append((10.0 / 7.0) * 0.25 * t ** 3)
        else:
            out.append(0.0)
    return out


def kernel_sigma2(h_s):
    n = 400001
    x = [ -2.0 * h_s + i * (4.0 * h_s / (n - 1)) for i in range(n) ]
    w = cubic_spline_1d(x, h_s)
    s = sum(w)
    return sum(xi * xi * wi for xi, wi in zip(x, w)) / s


def lsq_quadratic_peak(xs, ys):
    """Least-squares quadratic fit y = A + B u + C u^2, u = x - xm.

    Returns (peak_value, peak_x, second_derivative).  Normal equations with
    the symmetric-window simplifications (sum u = sum u^3 = 0).
    """
    n = len(xs)
    xm = sum(xs) / n
    u = [x - xm for x in xs]
    S1 = sum(uu for uu in u)                 # ~0
    S2 = sum(uu * uu for uu in u)
    S3 = sum(uu ** 3 for uu in u)           # ~0
    S4 = sum(uu ** 4 for uu in u)
    Ty = sum(ys)
    Tuy = sum(uu * y for uu, y in zip(u, ys))
    Tu2y = sum(uu * uu * y for uu, y in zip(u, ys))
    den = n * S4 - S2 * S2
    if abs(den) < 1e-30:
        k = max(range(n), key=lambda i: ys[i])
        return ys[k], xs[k], 0.0
    A = (Ty * S4 - S2 * Tu2y) / den
    C = (n * Tu2y - Ty * S2) / den
    B = (Tuy - C * S3) / S2
    if abs(C) < 1e-15:
        k = max(range(n), key=lambda i: ys[i])
        return ys[k], xs[k], 0.0
    up = -B / (2.0 * C)
    yv = A + B * up + C * up * up
    return yv, xm + up, 2.0 * C


def catmull_rom_at(grid, prof, R):
    """Cubic Catmull-Rom interpolation of the profile at radius R."""
    dr = grid[1] - grid[0]
    f = (R - grid[0]) / dr
    i = int(math.floor(f))
    i = max(1, min(i, len(grid) - 3))
    t = f - i
    p0, p1, p2, p3 = prof[i - 1], prof[i], prof[i + 1], prof[i + 2]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)


def recompute_sample(sample, dx):
    grid = sample["profile_grid"]
    prof = sample["profile_values"]
    h_s = 0.7 * 1.3 * dx            # PROFILE_SMOOTHING * h_factor * dx
    s2 = kernel_sigma2(h_s)
    k = max(range(len(prof)), key=lambda i: prof[i])
    lo, hi = max(0, k - 3), min(len(prof), k + 4)
    yv, xv, u2 = lsq_quadratic_peak(grid[lo:hi], prof[lo:hi])
    umax = yv - 0.5 * u2 * s2
    out = {"u_max": umax, "r_c": xv, "kernel_sigma2": s2}
    for R in (0.2, 0.5):
        out[f"circ_R{R:.1f}"] = 2.0 * math.pi * R * catmull_rom_at(grid, prof, R)
    return out


def main(results_path):
    r = json.load(open(results_path))
    report = {"source": str(results_path), "samples": {}}
    worst = 0.0
    for arm, runs in r["arms"].items():
        for run in runs:
            dx = run["dx"]
            for tk, s in run["samples"].items():
                mine = recompute_sample(s, dx)
                rows = {}
                for key in ("u_max", "r_c"):
                    ref_h = s[key]
                    rel = (mine[key] - ref_h) / ref_h
                    rows[key] = {"harness": ref_h, "audit": mine[key],
                                 "rel_diff_pct": rel * 100.0}
                    worst = max(worst, abs(rel))
                for R in (0.2, 0.5):
                    hk = f"R{R:.2f}"
                    ref_h = s["circulation"][hk]
                    rel = (mine[f"circ_R{R:.1f}"] - ref_h) / ref_h
                    rows[f"circ_{hk}"] = {"harness": ref_h,
                                          "audit": mine[f"circ_R{R:.1f}"],
                                          "rel_diff_pct": rel * 100.0}
                    worst = max(worst, abs(rel))
                report["samples"][f"{arm}|dx={dx}|t={tk}"] = rows
    report["worst_rel_diff_pct"] = worst * 100.0
    report["ok"] = worst < 0.0015
    out = HERE / "audit_recompute.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"worst |rel diff| audit-vs-harness: {worst*100.0:.4f} %")
    print("OK" if report["ok"] else "MISMATCH")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else str(HERE / "results.json")))
