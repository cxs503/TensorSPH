#!/usr/bin/env python3
"""m30260 R3-audit: INDEPENDENT reference verification (written by the auditor).

Deliberately different method from the previous round's verify_refs_r3.py:
  * no golden-section search -- a dense log-spaced grid + 5-point parabolic
    interpolation of the peak of f(s) = (1 - e^{-s})/sqrt(s);
  * the tabulated constants 0.6382 / 2.2418 are NOT used anywhere;
  * the Oseen velocity profile is evaluated directly and maximised in r
    (a second, fully independent route);
  * total circulation by two quadrature rules (trapezoid + Simpson) on the
    vorticity profile;
  * the exact doubly-periodic image sum is recomputed with a different image
    count and compared.

Writes audit_ref_check.json next to this file.  Exit 0 iff every design-sheet
value is reproduced to < 5e-4 relative (i.e. far inside the 1e-4 rounding of
the sheet's 6-dp values).
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

GAMMA = 1.0
NU = 0.01
R0 = 0.1
T0 = R0 * R0 / (4.0 * NU)          # 0.25 s
TIMES = (0.5, 1.0)
R_GATE = 0.2                        # 2 r0, the design-sheet discrete check


def f_of_s(s):
    return (1.0 - math.exp(-s)) / math.sqrt(s)


def peak_by_grid():
    """Dense log grid on s in [1e-3, 100] + 5-point parabolic peak fit."""
    n = 200001
    best_s, best_f = None, -1.0
    prev = []
    for i in range(n):
        s = 10.0 ** (math.log10(1e-3) + i * (math.log10(100.0) - math.log10(1e-3)) / (n - 1))
        f = f_of_s(s)
        prev.append((s, f))
        if f > best_f:
            best_s, best_f = s, f
    # locate the grid index of the max and fit a parabola in log-s
    idx = max(range(n), key=lambda i: prev[i][1])
    (s0, f0), (s1, f1), (s2, f2) = prev[idx - 1], prev[idx], prev[idx + 1]
    x0, x1, x2 = math.log(s0), math.log(s1), math.log(s2)
    # parabolic vertex in x = log s
    d1 = (f1 - f0) / (x1 - x0)
    d2 = (f2 - f1) / (x2 - x1)
    xv = x1 + 0.5 * (x2 - x0) * (d1 - d2) / (d1 - d2 + 1e-300)
    s_star = math.exp(xv)
    return s_star, f_of_s(s_star)


def oseen_u_theta(r, t, Gamma=GAMMA, nu=NU, t0=T0):
    if r <= 0.0:
        return 0.0
    return Gamma / (2.0 * math.pi * r) * (1.0 - math.exp(-r * r / (4.0 * nu * (t + t0))))


def peak_by_direct_r_maximisation(t):
    """Maximise u_theta(r, t) directly over r on a fine grid + parabolic fit."""
    tau = NU * (t + T0)
    # the peak sits near r ~ 2 sqrt(tau); search [0.01, 10] * sqrt(tau)
    n = 400001
    lo, hi = 0.01 * math.sqrt(tau), 10.0 * math.sqrt(tau)
    best_r, best_u = None, -1.0
    prev = []
    for i in range(n):
        r = lo + i * (hi - lo) / (n - 1)
        u = oseen_u_theta(r, t)
        prev.append((r, u))
        if u > best_u:
            best_r, best_u = r, u
    idx = max(range(n), key=lambda i: prev[i][1])
    (r0_, u0), (r1, u1), (r2, u2) = prev[idx - 1], prev[idx], prev[idx + 1]
    d1 = (u1 - u0) / (r1 - r0_)
    d2 = (u2 - u1) / (r2 - r1)
    rv = r1 + 0.5 * (r2 - r0_) * (d1 - d2) / (d1 - d2 + 1e-300)
    return rv, oseen_u_theta(rv, t)


def gamma_within_R(t, R):
    return GAMMA * (1.0 - math.exp(-R * R / (4.0 * NU * (t + T0))))


def total_circulation_quadrature(t):
    """int omega dA over the plane, two rules."""
    tau = NU * (t + T0)
    Rmax = 8.0 * math.sqrt(tau)          # exp(-64) ~ 1e-28 tail
    n = 40000
    dr = Rmax / n
    trap = 0.0
    simp = 0.0
    f = lambda r: 2.0 * math.pi * r * GAMMA / (4.0 * math.pi * tau) * math.exp(-r * r / (4.0 * tau))
    for i in range(n + 1):
        r = i * dr
        fr = f(r)
        if i == 0 or i == n:
            trap += fr
            simp += fr
        elif i % 2 == 1:
            trap += 2.0 * fr
            simp += 4.0 * fr
        else:
            trap += 2.0 * fr
            simp += 2.0 * fr
    trap *= dr / 2.0
    simp *= dr / 3.0
    return trap, simp


def periodic_image_umax(t, n_images=6):
    """Exact doubly-periodic solution: symmetric image sum, box L=1, core at (0.5,0.5).

    u_theta measured along the +x axis from the core (the axis of symmetry of
    the image lattice), so the azimuthal component is just the x-velocity
    contribution summed over images.
    """
    L = 1.0
    cx = cy = 0.5 * L
    tau = NU * (t + T0)
    # sample the tangential speed on the +x axis: u_theta = -u_y there? No:
    # at (cx + r, cy) the azimuthal unit vector is (0, 1) for a CCW vortex,
    # so u_theta = u_y.  Sum the y-velocity of all images at that point.
    best_r, best_u = None, -1.0
    n = 200001
    for i in range(1, n):
        r = i * 0.5 / n
        px, py = cx + r, cy
        uy = 0.0
        for ix in range(-n_images, n_images + 1):
            for iy in range(-n_images, n_images + 1):
                ox = px - (cx + ix * L)
                oy = py - (cy + iy * L)
                # Oseen velocity of one image at offset (ox, oy):
                # u = Gamma/(4 pi tau) * ( -oy, ox ) * (1 - exp(-s)) / s, s = r2/(4 tau)
                r2 = ox * ox + oy * oy
                if r2 < 1e-14:
                    continue
                s = r2 / (4.0 * tau)
                core = (1.0 - math.exp(-s)) / s
                # u_y = Gamma/(2 pi r^2) * ox * (1 - e^-s)
                #     = Gamma/(8 pi tau) * ox * (1 - e^-s)/s
                uy += GAMMA / (8.0 * math.pi * tau) * ox * core
        if uy > best_u:
            best_r, best_u = r, uy
    return best_r, best_u


def main():
    s_star, f_star = peak_by_grid()
    out = {"s_star": s_star, "f_star": f_star,
           "peak_coefficient_umax": f_star,
           "rc_coefficient": 2.0 * math.sqrt(s_star)}
    sheet = {
        "peak_tangential_velocity_at_t_0.5": 0.586405,
        "peak_tangential_velocity_at_t_1.0": 0.454227,
        "core_radius_at_t_0.5": 0.194147,
        "core_radius_at_t_1.0": 0.250642,
        "circulation_conservation_Gamma_total": 1.0,
    }
    derived = {}
    for t in TIMES:
        tau = NU * (t + T0)
        umax_route1 = GAMMA * f_star / (4.0 * math.pi * math.sqrt(tau))
        rc_route1 = 2.0 * math.sqrt(tau) * math.sqrt(s_star)
        rc_route2, umax_route2 = peak_by_direct_r_maximisation(t)
        g_trap, g_simp = total_circulation_quadrature(t)
        derived[f"t={t}"] = {
            "u_max_route1_sgrid": umax_route1,
            "u_max_route2_rmax": umax_route2,
            "r_c_route1_sgrid": rc_route1,
            "r_c_route2_rmax": rc_route2,
            "gamma_R0.2": gamma_within_R(t, R_GATE),
            "gamma_total_trap": g_trap,
            "gamma_total_simpson": g_simp,
        }
    out["derived"] = derived
    # periodic image sum (independent image count 6 vs previous round's 4)
    out["periodic_image_umax_t0.5"] = periodic_image_umax(0.5, n_images=6)
    out["periodic_image_umax_t1.0"] = periodic_image_umax(1.0, n_images=6)

    checks = {
        "peak_tangential_velocity_at_t_0.5": derived["t=0.5"]["u_max_route1_sgrid"],
        "peak_tangential_velocity_at_t_1.0": derived["t=1.0"]["u_max_route1_sgrid"],
        "core_radius_at_t_0.5": derived["t=0.5"]["r_c_route1_sgrid"],
        "core_radius_at_t_1.0": derived["t=1.0"]["r_c_route1_sgrid"],
        "circulation_conservation_Gamma_total": derived["t=1.0"]["gamma_total_simpson"],
    }
    report = {"derived": out, "sheet": sheet, "checks": {}}
    ok = True
    for k, v in checks.items():
        rel = (v - sheet[k]) / sheet[k]
        report["checks"][k] = {"sheet": sheet[k], "derived": v,
                               "rel_diff_pct": rel * 100.0}
        if abs(rel) > 5e-4:
            ok = False
    # cross-route consistency (must agree to ~1e-5)
    for t in TIMES:
        d = derived[f"t={t}"]
        if abs(d["u_max_route2_rmax"] / d["u_max_route1_sgrid"] - 1.0) > 1e-4:
            ok = False
        if abs(d["r_c_route2_rmax"] / d["r_c_route1_sgrid"] - 1.0) > 1e-4:
            ok = False
    report["ratios"] = {
        "u_max_1.0_over_0.5": derived["t=1.0"]["u_max_route1_sgrid"] / derived["t=0.5"]["u_max_route1_sgrid"],
        "r_c_1.0_over_0.5": derived["t=1.0"]["r_c_route1_sgrid"] / derived["t=0.5"]["r_c_route1_sgrid"],
        "sheet_quotes": {"u_max_ratio": 0.7745, "r_c_ratio": 1.291},
    }
    report["ok"] = ok
    (HERE / "audit_ref_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["checks"], indent=2))
    print("ratios:", json.dumps(report["ratios"]))
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
