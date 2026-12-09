#!/usr/bin/env python3
"""Report figures for SPH-BURGERS-1D-VISCOUS (m31014, R3 verification).

Reads results.json (written by run.py) -- zero hand-copied numbers.
Outputs:
  fig_profile.png   computed profile vs exact tanh at 3 resolutions
  fig_field.png     x-velocity field (1D-in-2D thin channel, y-uniform)
  fig_convergence.png  L2 rel error + per-quantity errors vs dx
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
U, NU = 1.0, 0.01
H, L = 0.05, 0.4  # channel height / domain length (case.json)


def tanh_profile(x):
    return -U * np.tanh(U * x / (2.0 * NU))


def main():
    res = json.load(open(HERE / "results.json"))
    per = res["per_resolution"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    # --- fig 1: profile comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, pr, c in zip(axes, per, colors):
        xg = np.array(pr["x_grid"])
        prof = np.array(pr["profile"])
        ref = tanh_profile(xg)
        ax.plot(xg, prof, "o-", ms=3, lw=1.2, color=c,
                label=f"SPH dx={pr['dx']}")
        ax.plot(xg, ref, "-", lw=1.5, color="k", label="exact tanh")
        ax.axvline(2 * NU * np.arctanh(0.5) / U, color="r", ls=":", lw=1,
                   label=r"$x_{1/2}=0.010986$")
        ax.set_title(f"dx={pr['dx']}  L2[0,0.1]={pr['l2_rel_error_0_to_0.1']*100:.2f}%")
        ax.set_xlabel("x (m)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("u (m/s)")
    fig.suptitle("1D viscous Burgers steady shock: SPH vs exact Cole-Hopf tanh "
                 "(m31014 R3, t=0.05, h_factor=0.7, c0=1e-6)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_profile.png", dpi=95)
    plt.close(fig)

    # --- fig 2: velocity field (1D-in-2D, y-uniform) ---
    pr = per[0]
    xg = np.array(pr["x_grid"])
    prof = np.array(pr["profile"])
    xf = np.linspace(-L / 2, L / 2, 400)
    uf = np.interp(xf, xg, prof)
    X, Y = np.meshgrid(xf, np.linspace(-H / 2, H / 2, 40))
    Uf = np.tile(uf, (Y.shape[0], 1))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    cs = ax.contourf(X, Y, Uf, levels=24, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    fig.colorbar(cs, ax=ax, label="u_x (m/s)")
    ax.plot(xf, tanh_profile(xf), "k--", lw=1.5, label="exact tanh profile")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Velocity field, thin channel H={H} (dx={pr['dx']}, "
                 f"field is y-uniform by construction)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig_field.png", dpi=95)
    plt.close(fig)

    # --- fig 3: convergence ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    dxs = [pr["dx"] for pr in per]
    l2s = [pr["l2_rel_error_0_to_0.1"] for pr in per]
    axes[0].loglog(dxs, l2s, "o-", lw=1.5,
                   label="L2 rel err over [0,0.1]")
    axes[0].axhline(0.05, color="r", ls="--", lw=1, label="rel_tol = 5%")
    axes[0].set_xlabel("dx (m)")
    axes[0].set_ylabel("relative L2 error")
    axes[0].set_title("Profile convergence")
    axes[0].legend(fontsize=8)
    qs = ["u_at_x_0.01", "u_at_x_0.02", "u_at_x_0.05",
          "shock_half_width_x_where_abs_u_0.5U"]
    for q, c in zip(qs, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
        axes[1].loglog(dxs, [pr["rel_error"][q] for pr in per], "o-",
                       lw=1.2, color=c, label=q)
    axes[1].axhline(0.05, color="k", ls="--", lw=1, label="rel_tol = 5%")
    axes[1].set_xlabel("dx (m)")
    axes[1].set_ylabel("relative error")
    axes[1].set_title("Per-quantity errors")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig_convergence.png", dpi=95)
    plt.close(fig)
    print("figures written:",
          [p.name for p in HERE.glob("fig_*.png")])


if __name__ == "__main__":
    main()
