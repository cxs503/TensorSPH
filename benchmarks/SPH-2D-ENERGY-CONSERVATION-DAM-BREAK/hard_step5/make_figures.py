"""Generate figures for the Hard-H8 report from machine-readable results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fixed_run import run_case_fixed
from tensorsph.dam_break import DamBreakConfig, run_case


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _series(result: dict, key: str) -> np.ndarray:
    return np.array([row[key] for row in result["samples"]], dtype=float)


def make_energy_and_front(final: dict, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = {("baseline", 16.0): "#4c78a8", ("baseline", 24.0): "#e45756",
              ("fixed", 16.0): "#54a24b", ("fixed", 24.0): "#b279a2"}
    for result in final["results"]:
        label = f"{result['mode']} H/dx={result['H_over_dx']:g}"
        color = colors[(result["mode"], result["H_over_dx"])]
        axes[0].plot(_series(result, "time"), _series(result, "E_over_E0"),
                     label=label, color=color, lw=1.6)
        axes[1].plot(_series(result, "time"), _series(result, "front"),
                     label=label, color=color, lw=1.6)
    axes[0].axhline(1.05, color="black", ls="--", lw=1.0, label="upper gate 1.05")
    axes[0].set(xlabel="time (s)", ylabel="E(t) / E0", title="Mechanical energy")
    axes[1].set(xlabel="time (s)", ylabel="front position (m)", title="Dam-break front")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(outdir / "energy_front_curves.png", dpi=180)
    plt.close(fig)


def make_budget(budget: dict, outdir: Path) -> None:
    labels = []
    pressure_ff = []
    pressure_fw = []
    viscosity = []
    boundary = []
    internal = []
    for result in budget["results"]:
        peak = max(result["records"], key=lambda row: row["E_over_E0"])
        e0 = result["E0_exact_J_per_m"]
        labels.append(f"H/dx={result['H_over_dx']:g}")
        pressure_ff.append(peak["exact_cum_pressure_work_ff"] / e0)
        pressure_fw.append(peak["exact_cum_pressure_work_fw"] / e0)
        viscosity.append(peak["exact_cum_viscous_work"] / e0)
        boundary.append(peak["exact_cum_boundary_work"] / e0)
        initial = result["records"][0]
        internal.append(
            (peak["internal_tait_one_sided"] - initial["internal_tait_one_sided"]) / e0
        )
    x = np.arange(len(labels))
    width = 0.16
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.bar(x - 2 * width, pressure_ff, width, label="pressure work: fluid-fluid")
    ax.bar(x - width, pressure_fw, width, label="pressure work: fluid-wall")
    ax.bar(x, viscosity, width, label="viscous work")
    ax.bar(x + width, boundary, width, label="boundary clamp work")
    ax.bar(x + 2 * width, internal, width, label="internal-energy increase")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("work / E0 at mechanical-energy peak")
    ax.set_title("Exact discrete energy budget of the baseline run")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(outdir / "energy_budget.png", dpi=180)
    plt.close(fig)


def make_ladder(outdir: Path) -> None:
    paths = {
        12.0: outdir / "ladder_h12.json",
        16.0: outdir / "final_every_step.json",
        24.0: outdir / "final_every_step.json",
        32.0: outdir / "ladder_h32.json",
    }
    rows = []
    for hdx, path in paths.items():
        data = _load(path)
        for mode in ("baseline", "fixed"):
            if hdx in (16.0, 24.0):
                result = next(r for r in data["results"]
                              if r["mode"] == mode and r["H_over_dx"] == hdx)
            else:
                result = next(r for r in data["results"] if r["mode"] == mode)
            rows.append((hdx, mode, result["max_E_over_E0"]))
    fig, ax = plt.subplots(figsize=(7.8, 4.6), constrained_layout=True)
    for mode, color, marker in (("baseline", "#e45756", "o"), ("fixed", "#54a24b", "s")):
        selected = sorted((hdx, value) for hdx, m, value in rows if m == mode)
        ax.plot([r[0] for r in selected], [r[1] for r in selected],
                marker=marker, color=color, lw=1.8, label=mode)
    ax.axhline(1.05, color="black", ls="--", lw=1.0, label="upper gate 1.05")
    ax.set(xlabel="H/dx", ylabel="max E(t) / E0", title="Resolution ladder")
    ax.set_xticks([12.0, 16.0, 24.0, 32.0])
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(outdir / "resolution_ladder.png", dpi=180)
    plt.close(fig)


def _cloud_cfg(hdx: float = 24.0, t_end: float = 0.4) -> DamBreakConfig:
    a = 0.2
    dx = 2.0 * a / hdx
    cfg = DamBreakConfig(
        dx=dx, pool_width=10.0 * a, column_width=a, column_height=2.0 * a,
        sound_speed=20.0, rho0=1000.0, gravity=9.81, viscosity=1.0e-6,
        max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    return cfg


def make_cloud(outdir: Path) -> None:
    torch.set_num_threads(1)
    cfg = _cloud_cfg()
    baseline = run_case(cfg, snapshot_times=[0.4])
    fixed = run_case_fixed(cfg, av_alpha=0.003, snapshot_times=[0.4])
    _, bp, bv = baseline.snapshots[0]
    _, fp, fv = fixed.snapshots[0]
    bs = torch.linalg.vector_norm(bv, dim=-1).cpu().numpy()
    fs = torch.linalg.vector_norm(fv, dim=-1).cpu().numpy()
    vmax = max(float(bs.max()), float(fs.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, pos, speed, title in (
        (axes[0], bp, bs, "baseline"),
        (axes[1], fp, fs, "fixed RK2 + AV"),
    ):
        xy = pos.cpu().numpy()
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=speed, s=10, cmap="viridis",
                        vmin=0.0, vmax=vmax)
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="x (m)", ylabel="y (m)", title=f"{title}, t=0.4 s")
        ax.grid(alpha=0.2)
    fig.colorbar(sc, ax=axes, shrink=0.85, label="speed (m/s)")
    fig.savefig(outdir / "particle_cloud_t04.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--skip-cloud", action="store_true")
    args = parser.parse_args()
    outdir = args.artifacts
    outdir.mkdir(parents=True, exist_ok=True)
    final = _load(outdir / "final_every_step.json")
    budget = _load(outdir / "energy_budget_exact.json")
    make_energy_and_front(final, outdir)
    make_budget(budget, outdir)
    make_ladder(outdir)
    if not args.skip_cloud:
        make_cloud(outdir)
    print(f"wrote figures to {outdir}")


if __name__ == "__main__":
    main()
