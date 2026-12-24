"""Generate report figures for SPH-2D-DENSITY-CURRENT from results.json.

Produces:
  * fig_front_speed.png  - front position x_f(t) per resolution + the Benjamin
    straight line (x_gate + U_ref t), and the measured head speed vs resolution.
  * fig_field.png        - final heavy-fluid mask (front shape) at the finest
    resolution, if final_positions were recorded.

Usage:
    python3 make_figures.py --results out/results.json --outdir out/figs
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def benjamin(g, rho1, rho2, h, H):
    gp = g * (rho1 - rho2) / rho1
    return (gp * h * (H - h) / (H + h)) ** 0.5, gp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    d = json.load(open(args.results))
    p = d["params"]
    U_ref, gp = benjamin(p["g"], p["rho1"], p["rho2"], p["h"], p["H"])
    gate = 0.5 * p["L"]
    res = d["results"]

    # ---- front position vs time ------------------------------------------- #
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for i, r in enumerate(res):
        t = np.array(r["front_times"])
        x = np.array(r["front_positions"])
        ax.plot(t, x, "-.", color=colors[i % 3], lw=1.2, ms=3,
                label=f"H/dx={r['resolution_H_over_dx']}  "
                      f"(U={r['U_measured']:.3f} m/s)")
    tline = np.linspace(0, p["t_end"], 50)
    ax.plot(tline, gate + U_ref * tline, "k--", lw=1.5,
            label=f"Benjamin (1968)  U={U_ref:.3f} m/s")
    ax.axvline(gate, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("front position x_f (m)")
    ax.set_title("Lock-exchange gravity current: front position")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_front_speed.png"), dpi=130)
    plt.close(fig)

    # ---- head speed vs resolution (convergence) --------------------------- #
    fig, ax = plt.subplots(figsize=(5.5, 4))
    rr = [r["resolution_H_over_dx"] for r in res]
    uu = [r["U_measured"] for r in res]
    ee = [abs(u - U_ref) / U_ref * 100 for u in uu]
    ax.semilogy(rr, ee, "o-", color="tab:red", lw=1.5)
    ax.axhline(10.0, color="gray", ls="--", lw=1, label="10% tolerance")
    ax.axhline(3.0, color="gray", ls=":", lw=1, label="3% (report gate)")
    for x, y, e in zip(rr, uu, ee):
        ax.annotate(f"{e:.1f}%", (x, y), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    ax.set_xlabel("H/dx (resolution)")
    ax.set_ylabel("|U - U_ref| / U_ref  (%)")
    ax.set_title("Front speed error vs resolution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_convergence.png"), dpi=130)
    plt.close(fig)

    # ---- final field (finest resolution) ---------------------------------- #
    finest = res[-1]
    if "final_positions" in finest and "is_heavy" in finest:
        pos = np.array(finest["final_positions"])
        heavy = np.array(finest["is_heavy"], dtype=bool)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.scatter(pos[~heavy, 0], pos[~heavy, 1], s=4, c="tab:cyan",
                   alpha=0.5, label="light (rho2)")
        ax.scatter(pos[heavy, 0], pos[heavy, 1], s=4, c="tab:blue",
                   alpha=0.8, label="heavy (rho1)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"Final particle field, H/dx="
                     f"{finest['resolution_H_over_dx']} (t={p['t_end']} s)")
        ax.legend(fontsize=8)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "fig_field.png"), dpi=130)
        plt.close(fig)

    print("figures written to", args.outdir)


if __name__ == "__main__":
    main()
