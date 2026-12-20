"""Plot the energy-budget diagnostic traces (E_k, E_p, E_mech vs E0)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = "artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/qw38"
fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for Hdx, color in ((16, "tab:blue"), (24, "tab:red")):
    d = json.load(open(os.path.join(base, f"diag_r{int(Hdx)}.json")))
    t = d["times"]
    ax = axes[0]
    ax.plot(t, [e / d["E0"] for e in d["E_k"]], color=color, alpha=0.5,
            label=f"H/dx={int(Hdx)} E_k/E0")
    ax.plot(t, [e / d["E0"] for e in d["E_p"]], color=color, alpha=0.5, ls="--",
            label=f"H/dx={int(Hdx)} E_p/E0")
    ax.plot(t, [e / d["E0"] for e in d["E_mech"]], color=color, lw=2,
            label=f"H/dx={int(Hdx)} E_mech/E0")
    ax2 = axes[1]
    ax2.plot(t, [r for r in d["rho_min_over_rho0"]], color=color, lw=1,
             label=f"H/dx={int(Hdx)} min rho/rho0")
    ax2.plot(t, [r for r in d["rho_max_over_rho0"]], color=color, lw=1, ls="--",
             label=f"H/dx={int(Hdx)} max rho/rho0")
axes[0].axhline(1.0, color="k", lw=0.8)
axes[0].axhline(1.05, color="k", lw=0.8, ls=":")
axes[0].set_ylabel("energy / E0")
axes[0].set_title("B2 dam break: mechanical energy budget (baseline solver)")
axes[0].legend(fontsize=8, ncol=2)
axes[1].set_ylabel("rho / rho0")
axes[1].set_xlabel("t (s)")
axes[1].legend(fontsize=8, ncol=2)
fig.tight_layout()
out = os.path.join(base, "energy_budget_baseline.png")
fig.savefig(out, dpi=140)
print("wrote", out)
