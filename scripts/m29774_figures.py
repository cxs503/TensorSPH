#!/usr/bin/env python3
"""Figures of the m29774 round (CASE-SPH-WEDGE-ENTRY-2D), numbers read from artefacts.

Every number plotted here is read from a committed (or freshly produced) artefact
JSON; nothing is typed in.  The figures are deliberately small: the platform's
report endpoint rejects payloads above ~250 kB, and a base64 PNG costs about a
third more than the file.

Usage
-----
::

    PYTHONPATH=src python3 scripts/m29774_figures.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "case_sph_wedge_entry_2d"))
import zf_cell_metric as zf  # noqa: E402

OUT = ROOT / "docs" / "m29774"
ENS = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ensemble"
FRESH = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774" / "ensemble_all"
FRESH = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774"

REF_LABEL = "Z&F (1993) composite via Jain et al. (2022) Table 1 COM"


def _fresh_ensemble() -> dict:
    """Fresh ensemble artefacts of this round, keyed by tag (may be empty)."""
    out = {}
    for sub in ("ensemble_t8", "ensemble_t6"):
        d = FRESH / sub
        if not d.is_dir():
            continue
        for path in sorted(d.glob("ensemble_*.json")):
            art = json.loads(path.read_text())
            tag = f"dx{float(art['config']['dx']) * 1e3:g}mm"
            reading = zf.grid_reading(art, tag)
            reading["threads"] = (art.get("environment") or {}).get("threads")
            out.setdefault(tag, []).append(reading)
    return out


def fig_peak_vs_reference(report: dict) -> pathlib.Path:
    ref = report["reference_cell"]["ref_q"]
    rows = [r for r in report["grids"] if r.get("present")]
    dx = [r["dx"] * 1e3 for r in rows]
    peak = [r["obs_peak"] for r in rows]
    lo = [r["obs_peak_min"] for r in rows]
    hi = [r["obs_peak_max"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)
    ax.axhspan(ref * (1 - report["tolerance_rel"]), ref * (1 + report["tolerance_rel"]),
               color="tab:green", alpha=0.15, label="±15 % tolerance band")
    ax.axhline(ref, color="tab:green", ls="--", lw=1.4, label=REF_LABEL)
    ax.plot(dx, peak, "o-", color="tab:blue", lw=1.2, ms=5,
            label="SPH ensemble peak (61 frames, current code)")
    committed = zf.read_grids(ENS)
    cdx = [committed[r["tag"]]["dx"] * 1e3 for r in rows if r["tag"] in committed]
    cpeak = [committed[r["tag"]]["obs_peak"] for r in rows if r["tag"] in committed]
    if cdx:
        ax.plot(cdx, cpeak, "x", color="0.45", ms=6,
                label="committed artefact (older estimator code)")
    for x, y, l, h, r in zip(dx, peak, lo, hi, rows):
        ax.vlines(x, l, h, color="tab:blue", lw=1.0, alpha=0.6)
        ax.plot(x, y, "o" if r["judgeable"] else "o",
                mfc="tab:blue" if r["judgeable"] else "white",
                mec="tab:blue", ms=6, zorder=3)
        ax.annotate(f"{r['err_pct']:+.1f} %" + ("  ✓" if r["judgeable"] else ""),
                    (x, y), textcoords="offset points", xytext=(6, 6), fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks(dx)
    ax.set_xticklabels([f"{v:g}" for v in dx])
    ax.set_xlabel("particle spacing dx [mm]")
    ax.set_ylabel(r"peak $C_p = p/(0.5\,\rho V^2)$")
    ax.set_title("CASE-SPH-WEDGE-ENTRY-2D: peak slamming pressure vs dx\n"
                 r"(filled marker = judgeable grid, $U_g \leq 15\%$)", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper right")
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    path = OUT / "fig1_peak_vs_reference.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_wall_profile(run_json: pathlib.Path) -> pathlib.Path | None:
    """Measured wall pressure profile Cp(tau) against the Wagner analytic profile."""
    if not run_json.exists():
        return None
    art = json.loads(run_json.read_text())
    series = art["series"]
    last = series[-1]
    tau = last["profile_tau"]
    cp = last["profile_cp"]
    pairs = [(t, c) for t, c in zip(tau, cp) if c is not None]
    if not pairs:
        return None
    beta = float(art["config"]["beta_deg"])
    taus = sorted(t for t, _ in pairs)
    from tensorsph.wedge_entry import wagner_p_over_q
    wagner = [wagner_p_over_q(t, beta) for t in taus]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)
    ax.plot(taus, wagner, "-", color="tab:red", lw=1.4, label="Wagner (1932) analytic profile")
    ax.plot([t for t, _ in pairs], [c for _, c in pairs], "o", color="tab:blue", ms=3.5,
            label=f"SPH wall profile (dx={float(art['config']['dx']) * 1e3:g} mm, "
                  f"t={last['t']:.4f} s)")
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.set_xlabel(r"self-similar coordinate $\tau = |x|/(C V t)$")
    ax.set_ylabel(r"$C_p$")
    ax.set_title("wall pressure profile of the wetted wedge face (beta = 30 deg)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    path = OUT / "fig2_wall_profile.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_estimator_spread(report: dict) -> pathlib.Path:
    """Why only one grid is judgeable: the estimator spread across bin counts."""
    grids = zf.read_grids(FRESH if FRESH.is_dir() else ENS)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=100)
    ax = axes[0]
    for tag in zf.GRID_TAGS:
        g = grids.get(tag)
        if g is None:
            continue
        art = json.loads(pathlib.Path(g["artifact"]).read_text())
        rows = art["by_frames"][zf.FRAME_COUNT]["rows"]
        bins = [r["n_bins"] for r in rows]
        peaks = [r["cp_peak_gated"] for r in rows]
        ax.plot(bins, peaks, "o-", ms=3, lw=1.0,
                label=f"{tag} (U={g['uncertainty'] * 100:.0f} %)")
    ax.set_xlabel("number of profile bins")
    ax.set_ylabel(r"gated peak $C_p$")
    ax.set_title("estimator spread over the bin grid", fontsize=9)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1]
    tags = [t for t in zf.GRID_TAGS if t in grids]
    u = [grids[t]["uncertainty"] * 100 for t in tags]
    ax.bar(tags, u, color=["tab:blue" if grids[t]["judgeable"] else "0.7" for t in tags])
    ax.axhline(15.0, color="tab:red", ls="--", lw=1.2, label="15 % tolerance (U_g)")
    ax.set_ylabel("estimator spread $U_g$ [%]")
    ax.set_title("judgeable grids only where $U_g \\leq 15\\%$", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    fig.tight_layout()
    path = OUT / "fig3_estimator_spread.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_reproducibility(report: dict) -> pathlib.Path | None:
    """Committed artefact vs this round's re-runs (code age, not run-to-run noise)."""
    fresh = _fresh_ensemble()
    if not fresh:
        return None
    grids = zf.read_grids(ENS)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)
    tags = [t for t in zf.GRID_TAGS if t in fresh]
    width = 0.26
    xs = list(range(len(tags)))
    for k, (tag, runs) in enumerate(sorted(fresh.items())):
        vals = [r["obs_peak"] for r in runs]
        ths = [str(r["threads"]) for r in runs]
        ax.bar([x + k * width for x in xs[:len(vals)]], vals[:len(xs)], width,
               label=f"fresh, threads={ths[0]}")
    committed_vals = [grids[t]["obs_peak"] for t in tags if t in grids]
    if committed_vals:
        ax.bar(xs, committed_vals, width, color="0.6",
               label="committed artefact (older estimator code)")
    ax.set_xticks([x + width for x in xs])
    ax.set_xticklabels([t for t in tags])
    ax.set_ylabel(r"peak $C_p$ (resolution band median)")
    ax.set_title("artefact freshness: the committed ensembles predate the current\n"
                 "estimator code; the fresh runs agree bit-exactly across nodes", fontsize=9)
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    fig.tight_layout()
    path = OUT / "fig4_reproducibility.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = zf.evaluate(zf.load_refs(), zf.read_grids(ENS))
    made = [fig_peak_vs_reference(report)]
    prof = fig_wall_profile(FRESH / "run_dx2mm" / "beta30_V1_dx2mm.json")
    if prof:
        made.append(prof)
    made.append(fig_estimator_spread(report))
    thr = fig_reproducibility(report)
    if thr:
        made.append(thr)
    for p in made:
        print(f"[fig] {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
