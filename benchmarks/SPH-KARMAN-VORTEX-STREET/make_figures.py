#!/usr/bin/env python3
"""Figures for the SPH-KARMAN-VORTEX-STREET report (m31762).

Reads the run outputs (force_history.npz, final_field.npz, results.json)
and writes the report PNGs.  All numbers are read from the JSON/NPZ
artifacts -- nothing is typed in.

    python benchmarks/SPH-KARMAN-VORTEX-STREET/make_figures.py \
        --out benchmarks/SPH-KARMAN-VORTEX-STREET/out \
        --figs benchmarks/SPH-KARMAN-VORTEX-STREET/figs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/SPH-KARMAN-VORTEX-STREET/out")
    ap.add_argument("--figs",
                    default="benchmarks/SPH-KARMAN-VORTEX-STREET/figs")
    args = ap.parse_args()
    out = Path(args.out)
    figs = Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)

    res = json.loads((out / "results.json").read_text())
    fh = np.load(out / "force_history.npz")
    t, fx, fy, vp = fh["t"], fh["fx"], fh["fy"], fh["vp"]
    ff = np.load(out / "final_field.npz")
    x, y, u, v = ff["x"], ff["y"], ff["u"], ff["v"]
    got = res["got"]
    ref = res["ref"]

    # ------------------------------------------------------------------ #
    # Fig 1: instantaneous velocity field + vorticity (vortex street)
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    speed = np.hypot(u, v)
    sc = ax[0].quiver(x, y, u, v, speed, scale=18, width=0.0012,
                      cmap="viridis")
    ax[0].set_title(f"velocity field at t = {ff['t']:.1f} (D/dx = "
                    f"{res['params']['D_over_dx']:.0f})")
    ax[0].set_xlabel("x / D")
    ax[0].set_ylabel("y / D")
    ax[0].set_aspect("equal")
    fig.colorbar(sc, ax=ax[0], label="|u| / U")

    # vorticity: interpolate u, v onto a grid, then central differences
    from scipy.interpolate import griddata
    gx = np.linspace(0, 24, 241)
    gy = np.linspace(0, 8, 81)
    GX, GY = np.meshgrid(gx, gy)
    U_g = griddata((x, y), u, (GX, GY), method="linear")
    V_g = griddata((x, y), v, (GX, GY), method="linear")
    du_dy = np.gradient(U_g, gy, gx)[0]
    dv_dx = np.gradient(V_g, gy, gx)[1]
    w = dv_dx - du_dy
    im = ax[1].contourf(GX, GY, w, levels=20, cmap="RdBu_r",
                        extend="both")
    ax[1].set_title("vorticity $\\omega = \\partial_y u - \\partial_x v$")
    ax[1].set_xlabel("x / D")
    ax[1].set_ylabel("y / D")
    ax[1].set_aspect("equal")
    fig.colorbar(im, ax=ax[1], label="$\\omega$ [1/s]")
    fig.tight_layout()
    fig.savefig(figs / "fig1_field.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # Fig 2: lift time history + FFT spectrum
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t, fy, lw=0.8)
    ax[0].set_title("cylinder lift $F_y(t)$ (measurement window)")
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("$F_y$ [N/m]")
    dt_s = t[1] - t[0]
    xw = fy - fy.mean()
    spec = np.abs(np.fft.rfft(xw * np.hanning(len(xw))))
    freqs = np.fft.rfftfreq(len(xw), dt_s)
    ax[1].plot(freqs, spec, lw=0.9)
    ax[1].axvline(got["shedding_frequency_Hz"], color="r", ls="--",
                  label=f"peak f = {got['shedding_frequency_Hz']:.4f} Hz")
    ax[1].set_xlim(0, 0.4)
    ax[1].set_title("FFT of lift (Hanning)")
    ax[1].set_xlabel("f [Hz]")
    ax[1].set_ylabel("|F|")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(figs / "fig2_lift_fft.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # Fig 3: drag history + mean
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(7, 3.8))
    qD = 0.5 * res["params"]["rho0"] * res["params"]["U"] ** 2 * res["params"]["D"]
    ax.plot(t, fx / qD, lw=0.8, label="instantaneous $C_D(t)$")
    ax.axhline(got["mean_drag_coefficient_Cd_at_Re100"], color="r", ls="--",
               label=f"mean $C_D$ = {got['mean_drag_coefficient_Cd_at_Re100']:.3f}")
    ax.axhline(ref["mean_drag_coefficient_Cd_at_Re100"], color="k", ls=":",
               label=f"ref $C_D$ = {ref['mean_drag_coefficient_Cd_at_Re100']}")
    ax.set_title("drag coefficient history")
    ax.set_xlabel("t")
    ax.set_ylabel("$C_D$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "fig3_drag.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # Fig 4: convergence (both resolutions, if the second results.json
    # is present as out40/results.json)
    # ------------------------------------------------------------------ #
    out40 = out.parent / "out40"
    if (out40 / "results.json").exists():
        res40 = json.loads((out40 / "results.json").read_text())
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        resx = [res, res40]
        dd = [r["params"]["D_over_dx"] for r in resx]
        ax[0].plot(dd, [r["got"]["strouhal_number_St_at_Re100"] for r in resx],
                   "o-")
        ax[0].axhline(ref["strouhal_number_St_at_Re100"], color="r", ls="--",
                     label=f"ref St = {ref['strouhal_number_St_at_Re100']}")
        ax[0].set_xscale("log")
        ax[0].set_xlabel("D/dx")
        ax[0].set_ylabel("St")
        ax[0].set_title("Strouhal number vs resolution")
        ax[0].legend()
        ax[1].plot(dd, [r["got"]["mean_drag_coefficient_Cd_at_Re100"]
                        for r in resx], "o-")
        ax[1].axhline(ref["mean_drag_coefficient_Cd_at_Re100"], color="r",
                     ls="--",
                     label=f"ref Cd = {ref['mean_drag_coefficient_Cd_at_Re100']}")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("D/dx")
        ax[1].set_ylabel("$C_D$")
        ax[1].set_title("mean drag vs resolution")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(figs / "fig4_convergence.png", dpi=100)
        plt.close(fig)

    print("figures written to", figs)


if __name__ == "__main__":
    main()
