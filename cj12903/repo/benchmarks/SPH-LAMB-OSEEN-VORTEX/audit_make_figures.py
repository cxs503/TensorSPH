#!/usr/bin/env python3
"""m30260 R3-audit: report figures from the fresh re-run results (cj7661)."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
r = json.load(open(HERE / "results.json"))

GAMMA, NU, T0 = 1.0, 0.01, 0.25


def oseen_ut(rr, t):
    out = []
    for x in rr:
        if x <= 0:
            out.append(0.0)
        else:
            out.append(GAMMA / (2 * math.pi * x) * (1 - math.exp(-x * x / (4 * NU * (t + T0)))))
    return out


def arm_run(arm, dx):
    for x in r["arms"][arm]:
        if abs(x["dx"] - dx) < 1e-12:
            return x
    raise KeyError


# ---- fig 1: azimuthal profiles, arm A dx=0.025, t=0.5 and t=1.0
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, t in zip(axes, (0.5, 1.0)):
    run = arm_run("A_isph_projection", 0.025)
    s = run["samples"][f"{t:.4f}"]
    grid, prof = s["profile_grid"], s["profile_values"]
    ax.plot(grid, prof, "o", ms=2.5, color="tab:blue", label="TensorSPH arm A (dx=0.025)")
    rr = [i * 0.002 for i in range(251)]
    ax.plot(rr, oseen_ut(rr, t), "-", color="tab:red", lw=1.5, label="exact Oseen")
    ax.axvline(s["r_c"], color="tab:blue", ls=":", lw=1)
    ax.annotate(f"r_c = {s['r_c']:.4f} m", (s["r_c"], 0.05), fontsize=8,
                xytext=(s["r_c"] + 0.03, 0.05))
    ax.set_xlabel("r [m]")
    ax.set_ylabel(r"$u_\theta$ [m/s]")
    ax.set_title(f"t = {t} s")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle("Lamb-Oseen vortex: azimuthal velocity profile (periodic box 1 m)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "audit_fig1_profiles.png", dpi=85)
plt.close(fig)

# ---- fig 2: decay law u_max(t) and core radius r_c(t)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
tt = [i * 0.01 for i in range(1, 101)]
umax_ex = [0.6381726863389514 * GAMMA / (4 * math.pi * math.sqrt(NU * (t + T0))) for t in tt]
rc_ex = [2.241906497565983 * math.sqrt(NU * (t + T0)) for t in tt]
axes[0].plot(tt, umax_ex, "-", color="tab:red", lw=1.5, label="exact Oseen decay")
for arm, mk, lab in (("A_isph_projection", "o", "arm A (ISPH)"),
                     ("B_wcspH_tgv_path", "s", "arm B (WCSPH)")):
    for dx, ms in ((0.05, 7), (0.025, 5)):
        run = arm_run(arm, dx)
        ts = [float(k) for k in run["samples"]]
        us = [run["samples"][k]["u_max"] for k in run["samples"]]
        axes[0].plot(ts, us, mk, ms=ms, color="tab:blue" if arm.startswith("A") else "tab:green",
                     label=f"{lab} dx={dx}")
axes[0].set_xlabel("t [s]")
axes[0].set_ylabel("u_max [m/s]")
axes[0].set_title("peak tangential velocity decay")
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.3)
for arm, mk, lab in (("A_isph_projection", "o", "arm A (ISPH)"),
                     ("B_wcspH_tgv_path", "s", "arm B (WCSPH)")):
    for dx, ms in ((0.05, 7), (0.025, 5)):
        run = arm_run(arm, dx)
        ts = [float(k) for k in run["samples"]]
        rs = [run["samples"][k]["r_c"] for k in run["samples"]]
        axes[1].plot(ts, rs, mk, ms=ms, color="tab:blue" if arm.startswith("A") else "tab:green",
                     label=f"{lab} dx={dx}")
axes[1].plot(tt, rc_ex, "-", color="tab:red", lw=1.5, label="exact Oseen growth")
axes[1].set_xlabel("t [s]")
axes[1].set_ylabel("r_c [m]")
axes[1].set_title("core radius growth")
axes[1].legend(fontsize=7)
axes[1].grid(alpha=0.3)
fig.suptitle("Lamb-Oseen viscous decay: measured vs exact (gated rung dx=0.025)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "audit_fig2_decay.png", dpi=85)
plt.close(fig)

# ---- fig 3: circulation within R=0.2 and R=0.5
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for R, ls in ((0.2, "-"), (0.5, "--")):
    g_ex = [GAMMA * (1 - math.exp(-R * R / (4 * NU * (t + T0)))) for t in tt]
    ax.plot(tt, g_ex, ls, color="tab:red", lw=1.5, label=f"exact Gamma(R={R})")
for arm, mk in (("A_isph_projection", "o"), ("B_wcspH_tgv_path", "s")):
    for dx in (0.05, 0.025):
        run = arm_run(arm, dx)
        for R, key in ((0.2, "R0.20"), (0.5, "R0.50")):
            ts = [float(k) for k in run["samples"]]
            cs = [run["samples"][k]["circulation"][key] for k in run["samples"]]
            ax.plot(ts, cs, mk, ms=5, color="tab:blue" if arm.startswith("A") else "tab:green",
                    label=f"arm {'A' if arm.startswith('A') else 'B'} dx={dx} R={R}"
                    if dx == 0.025 else None)
ax.set_xlabel("t [s]")
ax.set_ylabel("Gamma(R) [m$^2$/s]")
ax.set_title("circulation within fixed radius (solid: R=0.2 gated, dashed: R=0.5)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "audit_fig3_circulation.png", dpi=85)
plt.close(fig)
print("figures written to", FIG)
