#!/usr/bin/env python3
"""Figure generator for BENCH-SPH-ADVECTION-ROTATION (m34956).

Recomputes the fields through the *same* code path as run.py (imported, not
re-implemented) and writes the report figures into ``results/figures/``.
All numbers printed/annotated come from the recomputed fields or the
``results/*.json`` evidence files -- nothing is transcribed by hand.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import run as bench  # noqa: E402

CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]
FIGDIR = HERE / "results" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    dev = torch.float64
    # --- recompute fields through the benchmark's own code path ------------ #
    out = bench.run_case(P["grid"], P["T"], P["omega"], P["sigma"],
                         tuple(P["centre"]), tuple(P["pivot"]), P["kernel"],
                         P["h_factor"], P["recon_grid"], P["n_substeps"],
                         return_fields=True)
    c_sph = out["c_sph"].numpy()
    c_exact = out["c_exact"].numpy()
    rx = out["rx"].numpy()
    ry = out["ry"].numpy()
    xc_t = bench.centre_at(P["T"], torch.tensor(P["centre"], dtype=dev),
                           torch.tensor(P["pivot"], dtype=dev), P["omega"])
    xc_t = (float(xc_t[0]), float(xc_t[1]))

    # --- figure 1: fields + error ------------------------------------------ #
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    vmax = max(c_sph.max(), c_exact.max())
    im0 = ax[0].pcolormesh(rx, ry, c_sph, shading="auto", cmap="viridis",
                           vmin=0.0, vmax=vmax)
    ax[0].set_title(f"SPH-reconstructed field (grid {P['grid']})")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("y")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
    fig.colorbar(im0, ax=ax[0], label="c")
    im1 = ax[1].pcolormesh(rx, ry, c_exact, shading="auto", cmap="viridis",
                           vmin=0.0, vmax=vmax)
    ax[1].set_title("exact rotated Gaussian")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("y")
    ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    fig.colorbar(im1, ax=ax[1], label="c")
    err = c_sph - c_exact
    im2 = ax[2].pcolormesh(rx, ry, err, shading="auto", cmap="RdBu",
                           vmin=-abs(err).max(), vmax=abs(err).max())
    ax[2].set_title("error  c_sph - c_exact")
    ax[2].set_xlabel("x"); ax[2].set_ylabel("y")
    ax[2].set_xlim(0, 1); ax[2].set_ylim(0, 1)
    fig.colorbar(im2, ax=ax[2], label="c_sph - c_exact")
    for a in ax:
        a.plot(xc_t[0], xc_t[1], "k+", ms=10, mew=1.5)
    fig.suptitle("SPH-ADVECTION-ROTATION: Gaussian after one full rotation "
                 f"(omega*T = {P['omega']*P['T']:.4f} rad)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fields.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # --- figure 2: radial profile SPH vs exact ----------------------------- #
    dxr = rx - xc_t[0]
    dyr = ry - xc_t[1]
    r = np.sqrt(dxr**2 + dyr**2)
    rbins = np.linspace(0.0, 0.35, 141)
    idx = np.digitize(r.ravel(), rbins)
    prof_sph = np.array([c_sph.ravel()[idx == k].mean() if (idx == k).any()
                         else np.nan for k in range(1, len(rbins))])
    prof_ex = np.array([c_exact.ravel()[idx == k].mean() if (idx == k).any()
                        else np.nan for k in range(1, len(rbins))])
    rmid = 0.5 * (rbins[:-1] + rbins[1:])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(rmid, prof_ex, "k-", lw=2, label="exact Gaussian")
    ax.plot(rmid, prof_sph, "r--", lw=1.6, label="SPH reconstruction")
    ax.set_xlabel("r from rotated centre")
    ax.set_ylabel("c")
    ax.set_title("radial profile after one rotation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "profile.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # --- figure 3: convergence + sensitivity -------------------------------- #
    conv = json.loads((HERE / "results" / "convergence.json").read_text())
    sens = json.loads((HERE / "results" / "sensitivity.json").read_text())
    grids = [row["grid"] for row in conv["rows"]]
    e_l2 = [row["rel_l2_error"] for row in conv["rows"]]
    e_pk = [row["rel_peak_error"] for row in conv["rows"]]
    hfs = [row["h_factor"] for row in sens["rows"]]
    e_l2s = [row["rel_l2_error"] for row in sens["rows"]]

    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax[0].loglog(grids, e_l2, "o-", color="tab:blue", label="rel. L2 error")
    ax[0].loglog(grids, e_pk, "s--", color="tab:red", label="rel. peak error")
    # reference slope: 2nd order
    g0 = grids[0]
    ax[0].loglog([g0, grids[-1]], [e_l2[0], e_l2[0] * (g0 / grids[-1]) ** 2],
                 "k:", lw=1, label="2nd-order slope")
    ax[0].axhline(0.05, color="gray", lw=1, ls=":")
    ax[0].text(grids[-1] * 1.02, 0.05, "5% tol", fontsize=8, va="bottom")
    ax[0].set_xlabel("particle grid N (dx = 1/N)")
    ax[0].set_ylabel("relative error")
    ax[0].set_title("convergence (recon grid 256)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, which="both")
    ax[1].plot(hfs, e_l2s, "o-", color="tab:green")
    ax[1].axhline(0.05, color="gray", lw=1, ls=":")
    ax[1].text(hfs[-1] + 0.01, 0.05, "5% tol", fontsize=8, va="bottom")
    ax[1].set_xlabel("h_factor (h = h_factor * dx)")
    ax[1].set_ylabel("relative L2 error")
    ax[1].set_title(f"sensitivity at grid {sens['grid']}")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "convergence.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # --- console summary (zero hand-copy source for the report) ------------ #
    dxg = 1.0 / P["recon_grid"]
    l2_sph = float(np.sqrt((c_sph**2).sum()) * dxg)
    l2_ex = float(np.sqrt((c_exact**2).sum()) * dxg)
    summary = {
        "grid": P["grid"],
        "l2_norm_sph": l2_sph,
        "l2_norm_exact_numeric": l2_ex,
        "l2_norm_exact_analytic": P["sigma"] * math.sqrt(math.pi),
        "peak_sph": float(c_sph.max()),
        "peak_exact": float(c_exact.max()),
        "rel_l2_error": float(np.sqrt(((c_sph - c_exact)**2).sum()) * dxg / l2_ex),
        "centre_at_T": xc_t,
        "figures": sorted(f.name for f in FIGDIR.glob("*.png")),
    }
    (HERE / "results" / "figures_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
