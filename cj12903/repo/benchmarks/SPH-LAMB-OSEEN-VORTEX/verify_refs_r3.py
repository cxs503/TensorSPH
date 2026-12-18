#!/usr/bin/env python3
"""R3 independent reference verification (m30244).

Re-derives the five design-sheet reference values from first principles,
*without* importing the benchmark driver (run.py), so that the check is
independent of the harness code:

  u_theta(r, t) = Gamma / (2 pi r) * (1 - exp(-r^2 / (4 nu (t + t0))))

  (i)   u_max(t): maximise u_theta over r > 0 by golden-section search on
                 f(s) = (1 - e^{-s}) / sqrt(s), s = r^2 / (4 nu (t+t0));
  (ii)  r_c(t):   the maximising radius r* = 2 sqrt(nu (t+t0)) sqrt(s*);
  (iii) Gamma(R, t) = Gamma (1 - exp(-R^2 / (4 nu (t+t0))))  (circulation
                 enclosed by a circle of radius R, exact for the Oseen field);
  (iv)  total circulation: int omega dA over the whole plane = Gamma, with
                 omega(r) = Gamma / (4 pi nu (t+t0)) exp(-r^2 / (4 nu (t+t0))),
                 verified by direct quadrature of the vorticity profile.

Writes ref_check_r3.json next to this file.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

GAMMA = 1.0
NU = 0.01
R0 = 0.1
T0 = R0 * R0 / (4.0 * NU)          # = 0.25 s
SAMPLE_TIMES = (0.5, 1.0)
R_GATE = 0.2                        # 2 r0, the design sheet's discrete check radius


def golden_max(f, a, b, iters=200):
    """Maximise unimodal f on [a, b] by golden-section search."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return x, f(x)


def main():
    out = {}
    for t in SAMPLE_TIMES:
        tau = NU * (t + T0)
        # (i) maximise (1 - e^{-s}) / sqrt(s)
        s_star, f_star = golden_max(lambda s: (1.0 - math.exp(-s)) / math.sqrt(s),
                                    1e-6, 50.0)
        u_max = GAMMA * f_star / (4.0 * math.pi * math.sqrt(tau))
        # (ii) radius of the peak
        r_c = 2.0 * math.sqrt(tau) * math.sqrt(s_star)
        # (iii) circulation within R_GATE
        gamma_R = GAMMA * (1.0 - math.exp(-R_GATE ** 2 / (4.0 * tau)))
        # (iv) total circulation by direct quadrature of omega(r)
        n = 200000
        dr = 3.0 / n
        total = 0.0
        for i in range(n):
            r = (i + 0.5) * dr
            omega = GAMMA / (4.0 * math.pi * tau) * math.exp(-r * r / (4.0 * tau))
            total += omega * 2.0 * math.pi * r * dr
        out[f"t={t}"] = {
            "s_star": s_star,
            "u_max": u_max,
            "r_c": r_c,
            "gamma_R0.2": gamma_R,
            "gamma_total_quadrature": total,
        }

    sheet = {
        "peak_tangential_velocity_at_t_0.5": 0.586405,
        "peak_tangential_velocity_at_t_1.0": 0.454227,
        "core_radius_at_t_0.5": 0.194147,
        "core_radius_at_t_1.0": 0.250642,
        "circulation_conservation_Gamma_total": 1.0,
    }
    checks = {
        "peak_tangential_velocity_at_t_0.5": out["t=0.5"]["u_max"],
        "peak_tangential_velocity_at_t_1.0": out["t=1.0"]["u_max"],
        "core_radius_at_t_0.5": out["t=0.5"]["r_c"],
        "core_radius_at_t_1.0": out["t=1.0"]["r_c"],
        "circulation_conservation_Gamma_total": out["t=1.0"]["gamma_total_quadrature"],
    }
    report = {"derived": out, "sheet": sheet, "checks": {}}
    for k, v in checks.items():
        report["checks"][k] = {
            "sheet": sheet[k],
            "derived": v,
            "rel_diff_pct": (v - sheet[k]) / sheet[k] * 100.0,
        }
    # decay / growth ratios quoted in the design sheet
    report["ratios"] = {
        "u_max_1.0_over_0.5": out["t=1.0"]["u_max"] / out["t=0.5"]["u_max"],
        "r_c_1.0_over_0.5": out["t=1.0"]["r_c"] / out["t=0.5"]["r_c"],
        "sheet_quotes": {"u_max_ratio": 0.7745, "r_c_ratio": 1.291},
    }
    (HERE / "ref_check_r3.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["checks"], indent=2))
    print(json.dumps(report["ratios"], indent=2))
    worst = max(abs(c["rel_diff_pct"]) for c in report["checks"].values())
    print(f"worst |rel diff| vs design sheet: {worst:.3e} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
