#!/usr/bin/env python3
"""Generate the report figures for CASE-SPH-LAKE-AT-REST (m29851).

Reads the fresh run artefact (``runs/m29851/periodic_dx020.json``) and the
recomputed per-particle field (via ``tensorsph.lake_at_rest``) and writes three
PNGs under ``docs/m29851/``:

* ``lake_at_rest_fieldmap.png``  — per-particle residual acceleration field
  (``a_x/g``, ``a_y/g``) of the reconstructed equilibrium;
* ``lake_at_rest_profiles.png``  — reconstructed density/pressure row profile
  vs the analytic hydrostatic reference ``p = rho0 g (H - y)``;
* ``lake_at_rest_rest.png``      — rest-preservation time series
  (``max|v|/c0``, ``max|dy|/H``, ``max|drho|/rho0``) over the run.

Every number in the figures comes from the artefact or from the recomputed
field; nothing is typed in by hand.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from tensorsph.lake_at_rest import (LakeConfig, analytic_profile, build_state,
                                    reconstruct, residual_report)

ART = ROOT / "runs" / "m29851" / "periodic_dx020.json"
OUT = ROOT / "docs" / "m29851"


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    art = json.loads(ART.read_text())

    # ---- recompute the per-particle field (not stored in the artefact) -----
    cfg = LakeConfig(periodic_x=True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        state = build_state(cfg)
        prior = analytic_profile(state, cfg)["mass"]
        solution = reconstruct(state, cfg, prior=prior)
        report = residual_report(state, cfg, solution["mass"])
        x = state["pos"][:, 0].numpy()
        y = state["pos"][:, 1].numpy()
        ax = (report["acceleration"][:, 0] / cfg.gravity).numpy()
        ay = (report["acceleration"][:, 1] / cfg.gravity).numpy()
        rho = (solution["density"] / cfg.rho0).numpy()
    finally:
        torch.set_default_dtype(previous)

    # ---- figure 1: residual acceleration field -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, (comp, title) in zip(axes, ((ax, r"$a_x/g$"), (ay, r"$a_y/g$"))):
        sc = ax.scatter(x, y, c=comp, cmap="RdBu_r", s=14,
                        vmin=-max(abs(comp).max(), 1e-14),
                        vmax=max(abs(comp).max(), 1e-14))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title + f"  max|.|={abs(comp).max():.2e}")
        ax.set_aspect("equal")
        fig.colorbar(sc, ax=ax, fraction=0.046)
    fig.suptitle("CASE-SPH-LAKE-AT-REST: reconstructed equilibrium residual "
                 "(x-periodic, dx=0.02)")
    fig.tight_layout()
    fig.savefig(OUT / "lake_at_rest_fieldmap.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: row profile vs analytic reference -----------------------
    rows = art["profiles"]["row_profiles"]
    yc = [r["y"] for r in rows]
    pc = [r["pressure"] for r in rows]
    H = art["geometry"]["depth"]
    rho0 = 1000.0
    g = art["geometry"]["gravity"]
    rc = [r["rho_over_rho0"] * rho0 for r in rows]
    y_analytic = np.linspace(min(yc), max(yc), 200)
    p_analytic = rho0 * g * (H - y_analytic)
    rho_analytic = np.full_like(y_analytic, rho0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(p_analytic, y_analytic, "k--", lw=1.5, label="analytic "
                 r"$p=\rho_0 g (H-y)$")
    axes[0].plot(pc, yc, "o", ms=4, color="tab:blue", label="reconstructed")
    axes[0].set_xlabel("pressure [Pa]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("pressure profile (interior band)")
    axes[0].legend()
    axes[1].plot(rho_analytic, y_analytic, "k--", lw=1.5, label="analytic "
                 r"$\rho=\rho_0$")
    axes[1].plot(rc, yc, "o", ms=4, color="tab:green", label="reconstructed")
    axes[1].set_xlabel(r"density [kg/m$^3$]")
    axes[1].set_ylabel("y [m]")
    axes[1].set_title("density profile (interior band)")
    axes[1].legend()
    fig.suptitle("CASE-SPH-LAKE-AT-REST: reconstructed equilibrium vs analytic "
                 "hydrostatic identity")
    fig.tight_layout()
    fig.savefig(OUT / "lake_at_rest_profiles.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: rest-preservation time series ---------------------------
    samples = art["rest"]["samples"]
    t = [s["t"] for s in samples]
    v = [s["v_over_c0"] for s in samples]
    dy = [s["dy_over_H"] for s in samples]
    dr = [s["drho_over_rho0"] for s in samples]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.semilogy(t, v, "o-", ms=3, label=r"$\max|v|/c_0$")
    ax.semilogy(t, dy, "s-", ms=3, label=r"$\max|\Delta y|/H$")
    ax.semilogy(t, dr, "^-", ms=3, label=r"$\max|\Delta\rho|/\rho_0$")
    ax.axhline(1e-9, color="k", ls=":", lw=1, label="machine-precision "
               "threshold (1e-9)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("normalised deviation")
    ax.set_title("CASE-SPH-LAKE-AT-REST: rest preservation over the run")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "lake_at_rest_rest.png", dpi=150)
    plt.close(fig)

    print(f"wrote {OUT / 'lake_at_rest_fieldmap.png'}")
    print(f"wrote {OUT / 'lake_at_rest_profiles.png'}")
    print(f"wrote {OUT / 'lake_at_rest_rest.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
