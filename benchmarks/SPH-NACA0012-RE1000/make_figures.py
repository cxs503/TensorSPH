"""Figures for the SPH-NACA0012-RE1000 case.

    PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/make_figures.py

Reads ``out/metrics.json``, ``out/force_history.npz`` and the case geometry
and writes ``out/fig_geometry.png``, ``out/fig_forces.png`` and
``out/fig_window.png``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tensorsph.naca0012 import (  # noqa: E402
    Naca0012Config,
    naca0012_half_thickness,
    naca0012_particles,
    rotated_airfoil_frame,
)


def fig_geometry(cfg: Naca0012Config, outdir: Path) -> Path:
    fluid, wall, n_airfoil = naca0012_particles(cfg, torch.device("cpu"))
    body = wall[:n_airfoil].numpy()
    f = fluid.numpy()
    # zoom on the airfoil neighbourhood
    x0, x1 = cfg.airfoil_x - 0.4, cfg.airfoil_x + cfg.c + 0.4
    yc = 0.5 * cfg.domain_Ly
    y0, y1 = yc - 0.6, yc + 0.6
    zoom = (f[:, 0] > x0) & (f[:, 0] < x1) & (f[:, 1] > y0) & (f[:, 1] < y1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(f[zoom, 0], f[zoom, 1], s=4, c="#9ecae1", label="fluid lattice")
    ax.scatter(body[:, 0], body[:, 1], s=28, c="#cb181d", label="NACA0012 wall body")
    xs = np.linspace(0.0, 1.0, 400)
    yt = naca0012_half_thickness(torch.tensor(xs), cfg.thickness).numpy() * cfg.c
    ca, sa = np.cos(cfg.AoA_rad), np.sin(cfg.AoA_rad)
    xq, yq = cfg.airfoil_x + 0.25 * cfg.c, yc
    for sgn in (1.0, -1.0):
        X = (xs - 0.25) * cfg.c
        Y = sgn * yt
        wx = xq + X * ca + Y * sa
        wy = yq - X * sa + Y * ca
        ax.plot(wx, wy, "k--", lw=1.0,
                label="exact NACA0012" if sgn > 0 else None)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(f"NACA0012 body and fluid lattice at c/dx={cfg.c / cfg.dx:.0f}, "
                 f"AoA={cfg.AoA_deg:.0f} deg ({n_airfoil} body particles)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p = outdir / "fig_geometry.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_forces(outdir: Path) -> Path | None:
    hist = outdir / "force_history.npz"
    if not hist.exists():
        return None
    d = np.load(hist)
    t, cl, cd = d["t"], d["Cl"], d["Cd"]
    if t.size == 0:
        return None
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axs[0].plot(t, cl, lw=0.6, c="#08519c", label="instantaneous")
    axs[0].plot(t, np.cumsum(cl) / np.arange(1, cl.size + 1), lw=1.6,
                c="#cb181d", label="running mean")
    axs[0].axhline(0.078, ls="--", c="k", lw=1.0, label="ref Cl = 0.078")
    axs[0].set_ylabel("$C_l$")
    axs[0].legend(fontsize=8)
    axs[0].set_title("Airfoil force in the measurement window (c/dx=20)")
    axs[1].plot(t, cd, lw=0.6, c="#08519c", label="instantaneous")
    axs[1].plot(t, np.cumsum(cd) / np.arange(1, cd.size + 1), lw=1.6,
                c="#cb181d", label="running mean")
    axs[1].axhline(0.021, ls="--", c="k", lw=1.0, label="ref Cd = 0.021")
    axs[1].set_ylabel("$C_d$")
    axs[1].set_xlabel("t (c/U)")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    p = outdir / "fig_forces.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_window(metrics: dict, outdir: Path) -> Path | None:
    """Averaging-window sensitivity: mean over the last fraction of the window."""
    hist = outdir / "force_history.npz"
    if not hist.exists():
        return None
    d = np.load(hist)
    t, cl, cd = d["t"], d["Cl"], d["Cd"]
    if t.size < 10:
        return None
    fracs = np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    res = []
    for fr in fracs:
        k = max(1, int(round(fr * cl.size)))
        res.append((fr, cl[-k:].mean(), cd[-k:].mean()))
    res = np.array(res)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].plot(res[:, 0] * 100, res[:, 1], "o-")
    ax[0].axhline(0.078, ls="--", c="k")
    ax[0].set_xlabel("window fraction used (% of measurement window)")
    ax[0].set_ylabel("mean $C_l$")
    ax[1].plot(res[:, 0] * 100, res[:, 2], "o-")
    ax[1].axhline(0.021, ls="--", c="k")
    ax[1].set_xlabel("window fraction used (% of measurement window)")
    ax[1].set_ylabel("mean $C_d$")
    fig.suptitle("Averaging-window sensitivity (dashed: literature target)")
    fig.tight_layout()
    p = outdir / "fig_window.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "out"))
    args = ap.parse_args()
    outdir = Path(args.dir)
    cfg = Naca0012Config(dx=1.0 / 20)
    outdir.mkdir(parents=True, exist_ok=True)
    m = json.loads((outdir / "metrics.json").read_text()) if (outdir / "metrics.json").exists() else {}
    made = [fig_geometry(cfg, outdir)]
    for f in (fig_forces(outdir), fig_window(m, outdir)):
        if f is not None:
            made.append(f)
    print(json.dumps([str(p) for p in made], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
