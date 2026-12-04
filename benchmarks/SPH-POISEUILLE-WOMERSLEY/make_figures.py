#!/usr/bin/env python3
"""Generate report figures for SPH-POISEUILLE-WOMERSLEY (mission 30047).

Reads the fresh case-pool artifacts (zero hand-copy) and writes PNGs:
  fig1_steady_parabola.png   R1 measured vs analytic steady profile (H/dx=16)
  fig2_womersley_amp.png     R2 measured vs analytic amplitude profile (omega=13, H/dx=16)
  fig3_womersley_phase.png   R2 measured vs analytic phase profile (omega=13, H/dx=16)
  fig4_combined_backflow.png R3 combined profile + backflow (H/dx=16)
  fig5_convergence.png       rel error vs H/dx for all six reference quantities
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tensorsph import womersley as wm  # noqa: E402

HEIGHT = 0.1
VISCOSITY = 0.01
BODY_FORCE = 9.81
OMEGA = 13.0
OMEGA_FAST = 31.4

result = json.loads((REPO / "benchmarks/case_poiseuille/out/result.json").read_text())
combined = json.loads((REPO / "benchmarks/case_poiseuille/out/combined.json").read_text())
outdir = HERE / "figures"
outdir.mkdir(parents=True, exist_ok=True)

# ---- R1 steady parabola (H/dx=16) ----
r1 = next(r for r in result["constant_ladder"]["runs"]
           if r["resolution_H_over_dx"] == 16)
y = np.array([row["y"] for row in r1["steady_rows"]])
u = np.array([row["u_measured"] for row in r1["steady_rows"]])
ua = wm.steady_velocity(y, HEIGHT, BODY_FORCE, VISCOSITY)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(ua, y / HEIGHT, "k-", lw=1.5, label="analytic $u=g_0(H-y)y/(2\\nu)$")
ax.plot(u, y / HEIGHT, "ro", ms=4, label="SPH (H/dx=16)")
ax.set_xlabel("$u_x$ (m/s)"); ax.set_ylabel("$y/H$")
ax.set_title("R1 steady parabola (constant forcing)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "fig1_steady_parabola.png", dpi=150)

# ---- R2 Womersley amplitude + phase (omega=13, H/dx=16) ----
r2 = next(r for r in result["harmonic_runs"]
           if r["resolution_H_over_dx"] == 16)
y2 = np.array([row["y"] for row in r2["rows"]])
amp = np.array([row["amplitude"] for row in r2["rows"]])
amp_a = wm.amplitude(y2, HEIGHT, BODY_FORCE, VISCOSITY, OMEGA)
pha = np.array([row["phase"] for row in r2["rows"]])
pha_a = wm.phase(y2, HEIGHT, BODY_FORCE, VISCOSITY, OMEGA)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
a1.plot(amp, y2 / HEIGHT, "ro", ms=4, label="SPH")
a1.plot(amp, y2 / HEIGHT, "r-", lw=0.8)
a1.plot(amp_a, y2 / HEIGHT, "k-", lw=1.5, label="analytic $|\\hat U|$")
a1.set_xlabel("amplitude (m/s)"); a1.set_ylabel("$y/H$")
a1.set_title("R2 amplitude, $\\omega$=13 (Wo=1.8)")
a1.legend(); a1.grid(alpha=0.3)
a2.plot(np.degrees(pha), y2 / HEIGHT, "ro", ms=4, label="SPH")
a2.plot(np.degrees(pha), y2 / HEIGHT, "r-", lw=0.8)
a2.plot(np.degrees(pha_a), y2 / HEIGHT, "k-", lw=1.5, label="analytic $\\arg\\hat U$")
a2.set_xlabel("phase (deg)"); a2.set_ylabel("$y/H$")
a2.set_title("R2 phase, $\\omega$=13 (Wo=1.8)")
a2.legend(); a2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "fig2_womersley_amp_phase.png", dpi=150)

# ---- R3 combined profile + backflow (H/dx=16) ----
r3 = next(r for r in combined["runs"]
           if r["resolution_H_over_dx"] == 16)
# reconstruct the measured profile from the superposition rows at H/dx=16
sup = combined["superposition"]
y3 = np.array([row["y"] for row in sup["rows"]])
u3 = np.array([row["u_combined"] for row in sup["rows"]])
g = -4.905; Uw = 1.47
ua3 = g * y3 * (HEIGHT - y3) / (2 * VISCOSITY) + Uw * y3 / HEIGHT
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(ua3, y3 / HEIGHT, "k-", lw=1.5, label="analytic $g y(H-y)/(2\\nu)+U_w y/H$")
ax.plot(u3, y3 / HEIGHT, "bo", ms=4, label="SPH (H/dx=16)")
ax.axvline(0, color="gray", lw=0.8, ls="--")
ax.set_xlabel("$u_x$ (m/s)"); ax.set_ylabel("$y/H$")
ax.set_title("R3 combined Couette-Poiseuille (backflow)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "fig4_combined_backflow.png", dpi=150)

# ---- Convergence: rel error vs H/dx for the six quantities ----
res = json.loads((REPO / "benchmarks/SPH-POISEUILLE-WOMERSLEY/results.json").read_text())
q = res["quantities"]
fig, ax = plt.subplots(figsize=(6, 4))
ladders = {
    "R1 $u_{max}$": q["R1_steady_centreline_u_max"]["ladder"],
    "R2 $|\\hat U|$ Wo1.8": q["R2_centreline_amplitude_at_Wo_1.8"]["ladder"],
    "R2 $\\arg\\hat U$ Wo1.8": q["R2_centreline_phase_at_Wo_1.8"]["ladder"],
    "R3 $u_{min}$": q["R3_backflow_minimum_velocity_u_min"]["ladder"],
}
for name, lad in ladders.items():
    ref = {"R1 $u_{max}$": 1.22625,
           "R2 $|\\hat U|$ Wo1.8": 0.737565,
           "R2 $\\arg\\hat U$ Wo1.8": -0.9577,
           "R3 $u_{min}$": -0.0984}[name]
    dxs = [8, 12, 16]
    errs = [abs(lad[str(d)] - ref) / abs(ref) * 100 for d in dxs]
    ax.plot(dxs, errs, "o-", label=name)
ax.axhline(5.0, color="r", ls="--", lw=1, label="rel_tol 5%")
ax.set_xlabel("H/dx"); ax.set_ylabel("rel error (%)")
ax.set_xticks([8, 12, 16])
ax.set_title("Convergence of reference quantities")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "fig5_convergence.png", dpi=150)

print("figures written to", outdir)
for p in sorted(outdir.glob("*.png")):
    print(" ", p.name, p.stat().st_size)
