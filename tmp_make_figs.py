"""Generate report figures for SPH-SHALLOW-WATER-RITTER (m32639)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Load results
with open("benchmarks/SPH-SHALLOW-WATER-RITTER/results.json") as f:
    results = json.load(f)

g = 9.81
h0 = 1.0
L = 10.0
c0 = np.sqrt(g * h0)
t_measure = [0.5, 1.0, 1.5]

# --- Figure 1: front position vs time (SPH vs Ritter) ---
fig, ax = plt.subplots(figsize=(7, 5))
t_fine = np.linspace(0, 1.5, 200)
x_rit = L + 2 * c0 * t_fine  # Ritter front (absolute)
ax.plot(t_fine, x_rit, "k--", lw=2, label="Ritter (1892) $x_f = x_d + 2\\sqrt{gh_0}\\,t$")

colors = ["tab:blue", "tab:orange", "tab:green"]
for r, c in zip(results, colors):
    ts = [float(k) for k in r["front_at_times"]]
    xs = [r["front_at_times"][k] for k in r["front_at_times"]]
    ax.plot(ts, xs, "o-", color=c, lw=1.5, ms=6,
            label=f"SPH h/dx={r['h_over_dx']} (err@1s {r['errors']['front_position_at_t_1']['rel_error']*100:.1f}%)")

ax.axvline(1.0, color="gray", ls=":", lw=1)
ax.text(1.02, 12.5, "t = 1.0 s (reference)", fontsize=9, color="gray")
ax.set_xlabel("t (s)")
ax.set_ylabel("front position $x_f$ (m)")
ax.set_title("Shallow-water dam break: SPH front vs exact Ritter solution")
ax.legend(fontsize=9, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("docs/m32639/fig1_front_vs_time.png", dpi=150)
print("saved fig1")

# --- Figure 2: front error vs resolution (convergence) ---
fig2, ax2 = plt.subplots(figsize=(6, 4))
hdx = [r["h_over_dx"] for r in results]
err = [r["errors"]["front_position_at_t_1"]["rel_error"] * 100 for r in results]
derr = [r["errors"]["depth_at_dam"]["rel_error"] * 100 for r in results]
ax2.plot(hdx, err, "o-", color="tab:red", lw=1.5, ms=7, label="front position @ t=1s")
ax2.plot(hdx, derr, "s--", color="tab:blue", lw=1.5, ms=7, label="depth @ dam")
ax2.axhline(5.0, color="k", ls="--", lw=1.5, label="5% tolerance")
ax2.set_xlabel("resolution $h_0/\\Delta x$")
ax2.set_ylabel("relative error (%)")
ax2.set_title("Ritter benchmark: error vs resolution (FAIL)")
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig("docs/m32639/fig2_convergence.png", dpi=150)
print("saved fig2")

# --- Figure 3: depth profile at t=1.5 vs Ritter (h/dx=10) ---
# Reconstruct from the run (need a quick re-run at h/dx=10 to get the profile)
import torch
sys.path.insert(0, "src")
from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import wave_speed, particle_depth

dx = 0.1
cfg = DamBreakConfig(
    dx=dx, column_width=L, column_height=h0,
    tank_height=h0 + 0.5, pool_width=L + 2*2*c0*1.5,
    pool_depth=h0 + 0.5, sound_speed=10.0*c0, max_courant=0.3,
    device="cpu", wall_friction=0.0, hydrostatic_init=False,
)
cfg.dt = cfg.dt_from_courant()
cfg.steps = int(round(1.5 / cfg.dt))
cfg.output_every = max(1, int(0.01 / cfg.dt))
run = run_case(cfg)
pos = run.final_positions
bin_w = 2 * dx
x_centres, depths = particle_depth(pos, dx, bin_w, lo=0.0, hi=L + 2*2*c0*1.5)

# Ritter profile at t=1.5
t = 1.5
x_rit_prof = np.linspace(L - c0*t, L + 2*c0*t, 300)
h_rit = np.where(x_rit_prof < L - c0*t, h0,
                 np.where(x_rit_prof < L + 2*c0*t,
                          (2*c0 - (x_rit_prof - L)/t)**2 / (9*g), 0.0))

fig3, ax3 = plt.subplots(figsize=(7, 4))
ax3.plot(x_centres.numpy(), depths.numpy(), "o-", color="tab:red", ms=3, lw=1,
         label="SPH (h/dx=10, t=1.5s)")
ax3.plot(x_rit_prof, h_rit, "k--", lw=2, label="Ritter (t=1.5s)")
ax3.axvline(L, color="gray", ls=":", lw=1)
ax3.text(L+0.1, 0.9, "dam $x=10$ m", fontsize=9, color="gray")
ax3.set_xlabel("x (m)")
ax3.set_ylabel("depth h (m)")
ax3.set_title("Depth profile at t=1.5 s: SPH vs Ritter")
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)
ax3.set_xlim(0, 22)
fig3.tight_layout()
fig3.savefig("docs/m32639/fig3_depth_profile.png", dpi=150)
print("saved fig3")
