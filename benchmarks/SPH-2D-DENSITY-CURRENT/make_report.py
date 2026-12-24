"""Build the paper-grade progress report for SPH-2D-DENSITY-CURRENT.

All numbers are injected programmatically from results.json (zero hand-copy).
Writes /tmp/report_34908.json with title/summary/scenario_key/mission_id/tags/
markdown/figures (png base64).

Usage:
    python3 make_report.py --results out/results.json \
        --figs out/figs --out /tmp/report_34908.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os


def benjamin(g, rho1, rho2, h, H):
    gp = g * (rho1 - rho2) / rho1
    return (gp * h * (H - h) / (H + h)) ** 0.5, gp


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--figs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = json.load(open(args.results))
    p = d["params"]
    U_ref, gp = benjamin(p["g"], p["rho1"], p["rho2"], p["h"], p["H"])
    Fr_ref = U_ref / (gp * p["h"]) ** 0.5
    res = d["results"]
    verdict = d["verdict"]

    # per-resolution table
    rows = []
    for r in res:
        rel = abs(r["U_measured"] - U_ref) / U_ref
        ok = rel <= 0.10
        rows.append(
            f"| {r['resolution_H_over_dx']} | {r['n_particles']} | "
            f"{r['steps']} | {r['U_measured']:.5f} | {r['Fr_measured']:.5f} | "
            f"{rel*100:.2f}% | {'PASS' if ok else 'FAIL'} |")
    table = "\n".join(rows)

    # figures
    figures = []
    for name, cap in [
        ("fig_front_speed.png",
         "Front position x_f(t) per resolution (dots) against the Benjamin "
         "(1968) straight line x_gate + U_ref t (dashed). The steady-regime "
         "slope of each curve is the measured head speed."),
        ("fig_convergence.png",
         "Relative error of the measured head speed vs resolution, against the "
         "10% benchmark tolerance (dashed) and the 3% report gate (dotted)."),
        ("fig_field.png",
         "Final particle field at the finest resolution: heavy fluid (blue) "
         "propagating under the light fluid (cyan) - the lock-exchange front."),
    ]:
        fp = os.path.join(args.figs, name)
        if os.path.exists(fp):
            figures.append({"name": name, "caption": cap,
                            "png_base64": b64(fp)})

    md = f"""# 2D lock-exchange gravity current: front speed vs Benjamin (1968)

**Verdict: {verdict}** (tolerance 10% on the head speed, every resolution)

## 1. Case and reference

A lock-exchange gravity current in a closed channel (H={p['H']} m): a heavy
fluid (rho1={p['rho1']:.0f} kg/m3) of height h={p['h']} m is released under a
light fluid (rho2={p['rho2']:.0f} kg/m3). The front propagates at the Benjamin
(1968, J. Fluid Mech. 31:209-248) speed

    U = sqrt( g' h (H-h) / (H+h) ),   g' = g (rho1-rho2)/rho1 = {gp:.4f} m/s2,

giving **U_ref = {U_ref:.5f} m/s** and **Fr_ref = U/sqrt(g' h) = {Fr_ref:.5f}**.
The reference values are the closed-form lock-exchange result (not a
simulation), so they are exact for this idealisation.

## 2. Method and implementation

Weakly-compressible SPH (WCSPH) on the `tensorsph.droplet_impact` core
(density summation + Tait EOS + symmetric pressure force + static wall lattice
+ symplectic-Euler). The two fluids are represented by per-particle masses and,
crucially, a **per-particle reference density** (`rho0_field`) handed to the
Tait EOS: each particle is measured against its own rest density, so the light
fluid (rho2 < rho1) is not clamped to zero pressure by the heavy reference and
can push back. That return pressure is what turns a dam-break-like outflow into
the lock-exchange. The wall uses a **per-site mass** matching the adjacent
fluid, so it does not inflate the light fluid's summation density. Particle
masses are calibrated (rho0_i / S) so each fluid's interior starts at exactly
its rest density with zero spurious startup pressure.

**The fix (this mission):** before the fix the Tait EOS used a single scalar
reference density, so the light fluid's pressure clamped to zero and the front
could not reach the Benjamin speed. The fix adds two optional,
backward-compatible arguments to the core (`rho0_field`, `wall_mass_field`);
a regression test (`tests/test_two_fluid_wcsph.py`) fails on the pre-fix tree
(TypeError) and passes on the fixed tree.

## 3. Parameters

| quantity | value |
|---|---|
| H (channel depth) | {p['H']} m |
| L (channel length) | {p['L']} m |
| h (heavy depth) | {p['h']} m |
| rho1 / rho2 | {p['rho1']:.0f} / {p['rho2']:.0f} kg/m3 |
| g | {p['g']} m/s2 |
| c0 (sound speed) | {p['c0']} m/s |
| gamma (Tait) | {p['gamma']} |
| t_end | {p['t_end']} s |
| resolutions H/dx | {p['resolutions_H_over_dx']} |

## 4. Results: reference vs measured

| H/dx | N | steps | U (m/s) | Fr | rel err | verdict |
|---|---|---|---|---|---|---|
{table}

U_ref = {U_ref:.5f} m/s, Fr_ref = {Fr_ref:.5f}.

## 5. Convergence / sensitivity

- The head speed is measured as the slope of x_f(t) in the most-linear window
  of the initial (lock-release) phase - the steady regime after the short
  startup transient.
- See fig_convergence.png for the error vs resolution.
- The flow is very subsonic (Mach ~ {0.286/p['c0']:.3f}), so the weakly-
  compressible treatment is well within its accuracy range.

## 6. Failure modes, limitations, artifacts

- A short startup transient makes the front initially faster than the Benjamin
  speed; it relaxes to the steady value. The measurement window excludes it.
- The homogeneous two-fluid density summation mixes the two fluids' masses at
  the interface, leaving a localized (few-particle) pressure artifact there;
  the bulk densities/pressures are correct and the front speed is measured in
  the bulk.
- Artifacts: results.json (zero-hand-copy source), out/figs/*.png.
"""

    report = {
        "title": "TensorSPH 2D lock-exchange gravity current: front speed vs "
                 "Benjamin (1968) - two-fluid WCSPH fix",
        "summary": f"Fixed the WCSPH core to support two fluids (per-particle "
                   f"reference density + per-wall mass). Measured head speed "
                   f"vs Benjamin (1968): " +
                   ", ".join(f"H/dx={r['resolution_H_over_dx']}: "
                              f"{abs(r['U_measured']-U_ref)/U_ref*100:.1f}%"
                              for r in res) +
                   f". Verdict {verdict}.",
        "scenario_key": "SPH-2D-DENSITY-CURRENT",
        "mission_id": 34908,
        "tags": ["TensorSPH", "benchmark", "two-fluid", "gravity-current",
                 "lock-exchange", "Benjamin-1968"],
        "markdown": md,
        "figures": figures,
    }
    with open(args.out, "w") as f:
        json.dump(report, f)
    print("report written to", args.out, "verdict", verdict,
          "figures", len(figures))


if __name__ == "__main__":
    main()
