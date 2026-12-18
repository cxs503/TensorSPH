#!/usr/bin/env python3
"""BENCH-SPH-RISING-BUBBLE-HYSING: figures for the round-1 report.

Loads ``results/summary.json`` (zero hand-typed numbers) and renders:
1. bubble centre-of-mass trajectory ``y_cm(t)`` per ladder rung;
2. rise velocity ``v_y(t)`` (normalised by ``sqrt(g D)``) per rung, with the
   Hysing reference ``0.249`` drawn as a dashed line;
3. final density / phase field of the finest rung (Shepard-interpolated).

Writes ``results/figures/*.png``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CASE = json.loads((HERE / "case.json").read_text())
REF_CASE1 = float(CASE["ref"][0]["value"])
V_REF = float(np.sqrt(CASE["params"]["g"] * CASE["params"]["D"]))


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    rows = summary["rows"]
    figdir = RESULTS / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    # --- trajectory + rise velocity ------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for r in rows:
        traj = r["trajectory"]
        t = [tr["t"] for tr in traj]
        y = [tr["y_cm"] for tr in traj]
        v = [tr["v_y"] / V_REF for tr in traj]
        label = f"D/dx={r['d_over_dx']}"
        axes[0].plot(t, y, label=label, lw=1.5)
        axes[1].plot(t, v, label=label, lw=1.5)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("bubble centre-of-mass y [m]")
    axes[0].set_title("Rising-bubble trajectory")
    axes[0].legend()
    axes[1].axhline(REF_CASE1, color="k", ls="--", lw=1,
                    label=f"Hysing ref {REF_CASE1}")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("rise velocity / sqrt(gD) [-]")
    axes[1].set_title("Normalised rise velocity")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figdir / "trajectory_and_velocity.png", dpi=150)
    print(f"wrote {figdir / 'trajectory_and_velocity.png'}")

    # --- final field of the finest rung ---------------------------------- #
    finest = max(rows, key=lambda r: r["d_over_dx"])
    fields = finest.get("fields")
    if fields:
        fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
        x = np.array(fields["x"])
        y = np.array(fields["y"])
        rho = np.array(fields["rho"]).reshape(len(y), len(x))
        phase = np.array(fields["phase_index"]).reshape(len(y), len(x))
        im0 = axes2[0].imshow(rho.T, origin="lower", extent=[x[0], x[-1], y[0], y[-1]],
                              aspect="auto", cmap="viridis")
        axes2[0].set_title(f"density [kg/m^3]  (D/dx={finest['d_over_dx']})")
        fig2.colorbar(im0, ax=axes2[0])
        im1 = axes2[1].imshow(phase.T, origin="lower", extent=[x[0], x[-1], y[0], y[-1]],
                              aspect="auto", cmap="coolwarm", vmin=0, vmax=1)
        axes2[1].set_title("phase index (0=liquid, 1=gas)")
        fig2.colorbar(im1, ax=axes2[1])
        fig2.tight_layout()
        fig2.savefig(figdir / "final_field.png", dpi=150)
        print(f"wrote {figdir / 'final_field.png'}")


if __name__ == "__main__":
    main()
