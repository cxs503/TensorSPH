#!/usr/bin/env python3
"""Figures for BENCH-SPH-LAMB-OSEEN-VORTEX (reads results.json, writes PNGs).

    python benchmarks/SPH-LAMB-OSEEN-VORTEX/make_figures.py

Four figures:
  fig1_profiles.png      azimuthal u_theta(r) at t=0.5 / 1.0 vs the exact Oseen profile
  fig2_decay_law.png     u_max(t) vs the closed-form decay law, with the +-10 % band
  fig3_circulation.png   circulation inside R vs the closed form and the exact
                         doubly periodic (image sum) solution
  fig4_convergence.png   gated-quantity error vs dx for both arms (ladder)
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

CASE_DIR = Path(__file__).resolve().parent
REPO = CASE_DIR.parents[1]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location("lamb_run", CASE_DIR / "run.py")
lamb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lamb)

FIGDIR = CASE_DIR / "figures"
RESULTS = CASE_DIR / "results.json"


def closed_form_profile(r, t, Gamma, nu, t0):
    r = torch.as_tensor(r, dtype=torch.float64)
    s = r.clamp_min(1e-12)
    return (Gamma * (1.0 - torch.exp(-(s * s) / (4.0 * nu * (t + t0))))
            / (2.0 * math.pi * s)).numpy()


def main() -> int:
    res = json.loads(RESULTS.read_text())
    par = res["params"]
    Gamma, nu, t0 = par["Gamma"], par["nu"], par["t0"]
    box = par["box"][0]
    centre = 0.5 * box
    tol = res["verdict"]["tolerance"]["rel_tol"]
    FIGDIR.mkdir(parents=True, exist_ok=True)

    arms = res["arms"]
    fine = min(par["resolutions_dx"])

    def runs_of(arm):
        return sorted(arms[arm], key=lambda r: r["dx"])

    # ---------------------------------------------------------------- fig 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, t in zip(axes, par["sample_times"]):
        r = torch.linspace(1e-3, 0.5, 800, dtype=torch.float64)
        ax.plot(r.numpy(), closed_form_profile(r, t, Gamma, nu, t0), "k-", lw=2,
                label="exact Oseen (closed form)")
        for arm, colour in (("A_isph_projection", "tab:blue"), ("B_wcspH_tgv_path", "tab:orange")):
            run = [x for x in runs_of(arm) if abs(x["dx"] - fine) < 1e-12][0]
            m = run["samples"][f"{t:.4f}"]
            ax.plot(m["profile_grid"], m["profile_values"], color=colour, lw=1.6,
                    label=f"{'arm A (ISPH+projection)' if arm.startswith('A') else 'arm B (WCSPH)'}, dx={fine}")
        ax.set_xlabel("r [m]")
        ax.set_ylabel("u_theta(r) [m/s]")
        ax.set_title(f"t = {t} s")
        ax.set_xlim(0, 0.45)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Lamb-Oseen vortex in a periodic box: azimuthal tangential velocity")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_profiles.png", dpi=70)
    plt.close(fig)

    # ---------------------------------------------------------------- fig 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, arm in zip(axes, ("A_isph_projection", "B_wcspH_tgv_path")):
        run = [x for x in runs_of(arm) if abs(x["dx"] - fine) < 1e-12][0]
        hist = run["history"]
        ts = [h["t"] for h in hist]
        us = [h["u_max"] for h in hist]
        exact = [lamb.closed_form_umax(t, Gamma, nu, t0) for t in ts]
        ax.plot(ts, exact, "k-", lw=2, label="exact Oseen")
        ax.fill_between(ts, [(1 - tol) * e for e in exact], [(1 + tol) * e for e in exact],
                        color="0.85", label=f"+/-{int(tol*100)} % tolerance")
        ax.plot(ts, us, "o-", ms=3, color="tab:blue" if arm.startswith("A") else "tab:orange",
                label="TensorSPH")
        ax.set_xlabel("t [s]")
        ax.set_title("arm A (ISPH + projection)" if arm.startswith("A") else "arm B (WCSPH)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("u_max [m/s]")
    fig.suptitle(f"Peak tangential velocity decay, dx = {fine} m")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_decay_law.png", dpi=70)
    plt.close(fig)

    # ---------------------------------------------------------------- fig 3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    radii = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    for ax, t in zip(axes, par["sample_times"]):
        cf = [lamb.closed_form_gamma_R(R, t, Gamma, nu, t0) for R in radii]
        grid, prof = lamb.periodic_image_profile(t, Gamma, nu, par["r0"], box, centre)
        dr = float(grid[1] - grid[0])
        img = [2 * math.pi * R * float(prof[int(round(R / dr))]) for R in radii]
        ax.plot(radii, cf, "k-", lw=2, label="closed form Gamma(R,t)")
        ax.plot(radii, img, "k--", lw=1.4, label="exact doubly periodic (image sum)")
        for arm, colour in (("A_isph_projection", "tab:blue"), ("B_wcspH_tgv_path", "tab:orange")):
            run = [x for x in runs_of(arm) if abs(x["dx"] - fine) < 1e-12][0]
            m = run["samples"][f"{t:.4f}"]
            ax.plot(radii, [m["circulation"][f"R{R:.2f}"] for R in radii], "o-", ms=4,
                    color=colour,
                    label="arm A (ISPH+projection)" if arm.startswith("A") else "arm B (WCSPH)")
        ax.axvline(0.2, color="0.6", ls=":", lw=1)
        ax.set_xlabel("R [m]")
        ax.set_ylabel("circulation inside R [m2/s]")
        ax.set_title(f"t = {t} s")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Circulation enclosed by a circle of radius R (dotted: gated radius R = 2 r0)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_circulation.png", dpi=70)
    plt.close(fig)

    # ---------------------------------------------------------------- fig 4
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = {"peak_tangential_velocity": "u_max", "core_radius": "r_c",
              "circulation_conservation": "circulation(R=0.2)"}
    for arm, colour, marker in (("A_isph_projection", "tab:blue", "o"),
                                 ("B_wcspH_tgv_path", "tab:orange", "s")):
        for q, lbl in labels.items():
            xs, ys = [], []
            for run in runs_of(arm):
                for chk in res["verdict"]["arms"][arm][f"dx={run['dx']:.3f}"]["checks"]:
                    if chk["quantity"] == q:
                        xs.append(run["dx"])
                        ys.append(abs(chk["rel_err_pct"]))
            if xs:
                ax.plot(xs, ys, marker + "-", color=colour, alpha=0.55,
                        label=f"{'A' if arm.startswith('A') else 'B'}: {lbl}")
    ax.axhline(100 * tol, color="k", ls="--", lw=1, label="tolerance (10 %)")
    ax.set_xscale("log")
    ax.set_xlabel("dx [m]")
    ax.set_ylabel("|relative error| [%]")
    ax.set_title("Gated quantities vs resolution (ladder)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_convergence.png", dpi=70)
    plt.close(fig)

    print("figures written to", FIGDIR)
    for f in sorted(FIGDIR.glob("*.png")):
        print(" ", f.name, f.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
