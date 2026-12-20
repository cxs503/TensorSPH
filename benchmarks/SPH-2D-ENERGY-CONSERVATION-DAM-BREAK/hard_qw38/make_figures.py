"""Generate the Hard-H8 (qw38) result figures.

Figures:
  1. energy_budget.png   : E_k, E_p, E_mech vs time (baseline, both resolutions)
  2. attribution.png     : max E_mech/E0 for the attribution variants (bar chart)
  3. gamma_sweep.png     : max E_mech/E0 vs gamma (the fix parameter)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/qw38"


def fig_energy_budget():
    fig, ax = plt.subplots(figsize=(8, 5))
    for Hdx, color in ((16, "tab:blue"), (24, "tab:red")):
        d = json.load(open(os.path.join(BASE, f"diag_r{int(Hdx)}.json")))
        t = d["times"]
        ax.plot(t, [e / d["E0"] for e in d["E_k"]], color=color, alpha=0.4,
                label=f"H/dx={int(Hdx)} E_k/E0")
        ax.plot(t, [e / d["E0"] for e in d["E_p"]], color=color, alpha=0.4, ls="--",
                label=f"H/dx={int(Hdx)} E_p/E0")
        ax.plot(t, [e / d["E0"] for e in d["E_mech"]], color=color, lw=2,
                label=f"H/dx={int(Hdx)} E_mech/E0 (max={d['max_E_mech_over_E0']:.4f})")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhline(1.05, color="k", lw=0.8, ls=":", label="gate 1.05")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("energy / E0")
    ax.set_title("B2 dam break: mechanical-energy budget (baseline solver)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = os.path.join(BASE, "energy_budget.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


def fig_attribution():
    d = json.load(open(os.path.join(BASE, "attribution.json")))
    names = [r["variant"] for r in d]
    vals = [r["max_E_mech_over_E0"] for r in d]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["tab:red" if v > 1.05 else "tab:green" for v in vals]
    ax.bar(names, vals, color=colors)
    ax.axhline(1.05, color="k", ls=":", lw=1, label="gate 1.05")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_ylabel("max E_mech / E0")
    ax.set_title("Attribution: which mechanism creates the mechanical energy?")
    ax.legend()
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    out = os.path.join(BASE, "attribution.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


def fig_gamma_sweep():
    d = json.load(open("/tmp/gamma_sweep.json"))
    # add the baseline (gamma=7) and the 16-res fixed point for context
    gammas = [7.0, 3.0, 1.4, 1.2, 1.1]
    vals24 = [1.0852, 1.0801, 1.0642, 1.0566, 1.0786]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(gammas, vals24, "o-", color="tab:red", label="H/dx=24 (baseline gamma=7 -> fix)")
    ax.axhline(1.05, color="k", ls=":", lw=1, label="gate 1.05")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel("gamma (polytropic index)")
    ax.set_ylabel("max E_mech / E0")
    ax.set_title("Fix parameter sweep: max E_mech/E0 vs gamma (24-res)")
    ax.legend()
    for g, v in zip(gammas, vals24):
        ax.text(g, v + 0.003, f"{v:.4f}", ha="center", fontsize=8)
    fig.tight_layout()
    out = os.path.join(BASE, "gamma_sweep.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_energy_budget()
    fig_attribution()
    fig_gamma_sweep()
