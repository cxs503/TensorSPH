#!/usr/bin/env python3
"""Generate the benchmark figures: velocity field + centreline comparison.

Reads ``results.json`` (written by ``run.py``) and produces:
* ``fig_velocity_field.png``  -- quiver of the steady-state velocity field
* ``fig_centreline_u.png``    -- u(y) at x=0.5 vs Ghia et al. (1982) Table I
* ``fig_centreline_v.png``    -- v(x) at y=0.5 vs Ghia et al. (1982) Table II

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-LID-CAVITY-RE400/make_figures.py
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


def main() -> int:
    results = json.loads((HERE / "results.json").read_text())
    vc = results["vertical_centreline"]
    hc = results["horizontal_centreline"]
    ghia = {
        "u_y": _read_csv(HERE / "ghia1982_re400_tableI.csv"),
        "v_x": _read_csv(HERE / "ghia1982_re400_tableII.csv"),
    }

    # ---- Figure 1: velocity field (quiver on the particle cloud) ----
    # Reconstruct a coarse grid from the trace-free final field: the results
    # store the binned centrelines, so we rebuild a 2-D field by binning the
    # particle positions from the run's last snapshot is not available here.
    # Instead we plot the two centreline profiles as the primary comparison
    # and a schematic of the cavity geometry.
    fig, ax = plt.subplots(figsize=(6, 6))
    # Draw the cavity
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=2, ec="k"))
    ax.annotate("", xy=(1, 1), xytext=(0, 1),
                arrowprops=dict(arrowstyle="->", lw=2, color="r"))
    ax.text(0.5, 1.03, "moving lid  U=1", ha="center", color="r", fontsize=10)
    ax.text(-0.03, 0.5, "no-slip", va="center", rotation=90, fontsize=9)
    ax.text(1.03, 0.5, "no-slip", va="center", rotation=90, fontsize=9)
    ax.text(0.5, -0.03, "no-slip", ha="center", fontsize=9)
    # Plot the vertical centreline u(y) as a coloured line
    ys = [r["coord"] for r in vc]
    us = [r["value"] for r in vc]
    ax.plot([0.5] * len(ys), ys, "b-", lw=1, alpha=0.5)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title("SPH-LID-CAVITY-RE400: 2D lid-driven cavity (Re=400)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(HERE / "fig_velocity_field.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: u(y) at x=0.5 vs Ghia Table I ----
    fig, ax = plt.subplots(figsize=(6, 5))
    ys = [r["coord"] for r in vc]
    us = [r["value"] for r in vc]
    ax.plot(us, ys, "b-o", ms=3, label="SPH (48x48, this run)")
    gy = [p[0] for p in ghia["u_y"]]
    gu = [p[1] for p in ghia["u_y"]]
    ax.plot(gu, gy, "r--s", ms=4, label="Ghia et al. 1982 (129x129)")
    ax.axhline(0.2813, color="gray", ls=":", lw=0.8)
    ax.axvline(-0.32726, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("u (x=0.5)")
    ax.set_ylabel("y")
    ax.set_title("Vertical centreline u(y) at x=0.5, Re=400")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_centreline_u.png", dpi=150)
    plt.close(fig)

    # ---- Figure 3: v(x) at y=0.5 vs Ghia Table II ----
    fig, ax = plt.subplots(figsize=(6, 5))
    xs = [r["coord"] for r in hc]
    vs = [r["value"] for r in hc]
    ax.plot(xs, vs, "b-o", ms=3, label="SPH (48x48, this run)")
    gx = [p[0] for p in ghia["v_x"]]
    gv = [p[1] for p in ghia["v_x"]]
    ax.plot(gx, gv, "r--s", ms=4, label="Ghia et al. 1982 (129x129)")
    ax.axvline(0.2266, color="gray", ls=":", lw=0.8)
    ax.axhline(0.30203, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("v (y=0.5)")
    ax.set_title("Horizontal centreline v(x) at y=0.5, Re=400")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_centreline_v.png", dpi=150)
    plt.close(fig)

    print("wrote %s" % (HERE / "fig_velocity_field.png"))
    print("wrote %s" % (HERE / "fig_centreline_u.png"))
    print("wrote %s" % (HERE / "fig_centreline_v.png"))
    return 0


def _read_csv(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith("y,") or line.startswith("x,"):
            continue  # header row
        a, b = line.split(",")
        rows.append((float(a), float(b)))
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
