#!/usr/bin/env python3
"""SPH-ACOUSTIC-RESONANCE-2D: 2D standing acoustic wave resonance in a periodic box.

Physics
-------
Small-amplitude standing acoustic waves in a doubly periodic square box of side
``L`` (``rho0 = 1000``, Tait EOS with ``c0 = 20`` m/s).  The linear acoustic
eigenmodes of the box are

    phi_mn(x, y) = cos(2 pi m x / L) cos(2 pi n y / L),
    f_mn         = c0 sqrt(m^2 + n^2) / L,        m, n = 0, 1, 2, ...

(Lighthill, *Waves in Fluids* 1978, Sec. 1; Kinsler et al., *Fundamentals of
Acoustics* 2000, Sec. 5).  The benchmark initialises a single mode (m, n)
directly -- a zero-mean density perturbation at rest -- and verifies that the
2-D discrete SPH operators (pressure gradient + Tait EOS + particle motion)
reproduce the modal frequency without numerical frequency error.

Reference values are **evaluated in code** from the closed form
``f_mn = c0 sqrt(m^2+n^2)/L`` (no hand-copied numbers); the closed form is the
eigenvalue ladder of the 2-D wave equation on a torus and is checked in
:func:`verify_reference` against the linear standing-wave structure.

Usage::

    PYTHONPATH=src:. python benchmarks/SPH-ACOUSTIC-RESONANCE-2D/run.py
    PYTHONPATH=src:. python benchmarks/SPH-ACOUSTIC-RESONANCE-2D/run.py \
        --c0 20 --L 1.0 --modes 1 2 --resolutions 40 80
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tensorsph.acoustics.resonance_2d import (  # noqa: E402
    Resonance2DConfig,
    run_resonance_2d,
    measure_modal_frequency,
    modal_frequency,
)

OUT = REPO / "benchmarks" / "SPH-ACOUSTIC-RESONANCE-2D"

#: Case constants (from the predeclared case spec, case.json).
RHO0 = 1000.0
GAMMA = 7.0
MA = 5e-4
H_FACTOR = 1.3
CFL = 0.2
T_END = 0.2          # s (4 periods of (1,0), 8 periods of (2,0))
N_OUT = 201

#: Predeclared threshold (case spec tolerance).  Do not edit after a result.
REL_TOL = 0.02
GATE_QUANTITY = "measured_modal_frequency_rel_error_vs_closed_form"


# --------------------------------------------------------------------------- #
# Exact reference (evaluated, never transcribed)
# --------------------------------------------------------------------------- #
def modal_freq_closed_form(c0: float, L: float, m: int, n: int) -> float:
    """Closed-form modal frequency ``f_mn = c0 sqrt(m^2+n^2) / L`` [Hz]."""
    return c0 * math.sqrt(m * m + n * n) / L


def verify_reference(c0: float, L: float, modes) -> dict:
    """Independently check the closed-form modal ladder.

    The 2-D wave equation on a torus, ``(1/c0^2) p_tt = p_xx + p_yy``, has
    eigenmodes ``cos(2 pi m x/L) cos(2 pi n y/L)`` with
    ``omega_mn = c0 * 2 pi sqrt(m^2+n^2)/L``.  We verify (i) the ladder is
    monotone in ``sqrt(m^2+n^2)``, (ii) the (1,0) and (0,1) modes are
    degenerate (box symmetry), and (iii) the (1,1) mode sits at
    ``sqrt(2)`` times the (1,0) mode.
    """
    checks = {}
    f10 = modal_freq_closed_form(c0, L, 1, 0)
    f01 = modal_freq_closed_form(c0, L, 0, 1)
    f11 = modal_freq_closed_form(c0, L, 1, 1)
    f20 = modal_freq_closed_form(c0, L, 2, 0)
    checks["f10"] = f10
    checks["f01"] = f01
    checks["f11"] = f11
    checks["f20"] = f20
    checks["degeneracy_f10_eq_f01"] = bool(np.isclose(f10, f01, rtol=1e-12))
    checks["f11_over_f10"] = f11 / f10
    checks["f11_over_f10_is_sqrt2"] = bool(np.isclose(f11 / f10, math.sqrt(2.0), rtol=1e-12))
    checks["f20_over_f10"] = f20 / f10
    checks["f20_over_f10_is_2"] = bool(np.isclose(f20 / f10, 2.0, rtol=1e-12))
    checks["monotone"] = bool(f10 < f11 < f20)
    return checks


def parse_mode(tok: str):
    if "," in tok:
        m, n = tok.split(",")
        return int(m), int(n)
    return int(tok), 0


# --------------------------------------------------------------------------- #
# one (mode, resolution) run
# --------------------------------------------------------------------------- #
def run_one(mode, n_side: int, c0: float, L: float) -> dict:
    m, n = mode
    cfg = Resonance2DConfig(
        n_side=n_side, L=L, rho0=RHO0, c0=c0, gamma=GAMMA, Ma=MA,
        mode=mode, t_end=T_END, h_factor=H_FACTOR, cfl=CFL, n_out=N_OUT,
    )
    t0 = time.time()
    res = run_resonance_2d(cfg)
    meas = measure_modal_frequency(res["snapshots"], cfg)
    f_ref = modal_freq_closed_form(c0, L, m, n)
    f_got = meas["f_measured"]
    rel_err = abs(f_got - f_ref) / abs(f_ref)
    wall = time.time() - t0
    return {
        "mode": [m, n],
        "n_side": n_side,
        "L_over_dx": n_side,
        "dx": cfg.dx,
        "h": cfg.h,
        "n_particles": cfg.n_particles,
        "steps": res["diagnostics"]["steps"],
        "dt": res["diagnostics"]["dt"],
        "wall_s": wall,
        "f_ref_Hz": f_ref,
        "f_got_Hz": f_got,
        "f_zero_cross_check_Hz": meas["f_zero_cross_check"],
        "rel_error": rel_err,
        "pass": bool(rel_err <= REL_TOL),
        "fit_residual_rms_rel": meas["fit_residual_rms_rel"],
        "fit_amplitude": meas["fit_amplitude"],
        "density_mean_drift_rel": res["diagnostics"]["density_mean_drift_rel"],
        "velocity_mean_drift_rel": res["diagnostics"]["velocity_mean_drift_rel"],
        "max_velocity": res["diagnostics"]["max_velocity"],
        "expected_velocity_amplitude": c0 * MA,
        "Pmn_real": meas["Pmn_real"],
        "times": meas["times"],
    }


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def make_plots(results: list, c0: float, L: float, out_dir: Path) -> list:
    """Generate the benchmark figures; return a list of (name, caption)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []

    # --- figure 1: measured vs reference modal frequency by resolution ---
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for res_label, marker in zip(sorted({r["n_side"] for r in results}), ["o", "s"]):
        sub = [r for r in results if r["n_side"] == res_label]
        sub.sort(key=lambda r: r["f_ref_Hz"])
        refs = [r["f_ref_Hz"] for r in sub]
        gots = [r["f_got_Hz"] for r in sub]
        ax.plot(refs, gots, marker=marker, ls="-", label=f"L/dx={res_label}")
        for r in sub:
            ax.annotate(f"({r['mode'][0]},{r['mode'][1]})",
                        (r["f_ref_Hz"], r["f_got_Hz"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=8)
    lo = min(min(r["f_ref_Hz"] for r in results), min(r["f_got_Hz"] for r in results))
    hi = max(max(r["f_ref_Hz"] for r in results), max(r["f_got_Hz"] for r in results))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x (no error)")
    ax.set_xlabel("reference f_mn = c0$\\sqrt{m^2+n^2}$/L  [Hz]")
    ax.set_ylabel("measured modal frequency  [Hz]")
    ax.set_title("SPH-ACOUSTIC-RESONANCE-2D: measured vs reference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = out_dir / "freq_measured_vs_ref.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    figs.append(("freq_measured_vs_ref.png",
                 "Measured modal frequency vs the closed-form reference "
                 "f_mn=c0*sqrt(m^2+n^2)/L for both modes at L/dx=40 and 80; "
                 "the dashed line is the no-error diagonal."))

    # --- figure 2: density-mode time series + fit for each (mode, res) ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    order = sorted(results, key=lambda r: (r["mode"][0] + r["mode"][1], r["n_side"]))
    for ax, r in zip(axes.ravel(), order[:4]):
        t = np.array(r["times"])
        P = np.array(r["Pmn_real"])
        ax.plot(t * 1e3, P, lw=1, label="SPH density mode")
        # overlay the fitted cosine
        # re-derive fit params from the stored series via a quick re-fit
        from scipy.optimize import least_squares
        def resid(p):
            A, w, ph = p
            return A * np.cos(w * t + ph) - P
        f0 = r["f_got_Hz"]
        sol = least_squares(resid, [np.max(np.abs(P)), 2 * np.pi * f0, 0.0],
                            method="lm")
        A, w, ph = sol.x
        ax.plot(t * 1e3, A * np.cos(w * t + ph), "r--", lw=1,
                label=f"fit f={w / (2 * np.pi):.3f} Hz")
        ax.set_title(f"mode ({r['mode'][0]},{r['mode'][1]}), L/dx={r['n_side']}",
                     fontsize=10)
        ax.set_ylabel("density mode  [kg/m$^3$]")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel("time  [ms]")
    axes[1, 1].set_xlabel("time  [ms]")
    fig.suptitle("Standing-wave density mode P_mn(t) vs fitted cosine", y=1.0)
    fig.tight_layout()
    p2 = out_dir / "density_mode_timeseries.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    figs.append(("density_mode_timeseries.png",
                 "The (m,n) density Fourier mode P_mn(t) for each run (black) "
                 "with the fitted cosine A cos(omega t + phi) (red dashed); "
                 "the fit frequency is the measured modal frequency."))

    # --- figure 3: field snapshot (density perturbation) for (1,0) @ 40 ---
    snap = _load_snapshot(mode=(1, 0), n_side=40, c0=c0, L=L)
    if snap is not None:
        x, rho = snap
        n = 40
        drho = (rho - RHO0).reshape(n, n)
        fig, ax = plt.subplots(figsize=(5.6, 5.6))
        im = ax.imshow(drho.T, origin="lower", cmap="RdBu_r",
                       extent=[0, L, 0, L], aspect="equal")
        ax.set_xlabel("x  [m]")
        ax.set_ylabel("y  [m]")
        ax.set_title("density perturbation rho-rho0, mode (1,0), L/dx=40\n"
                     "(one acoustic half-period after start)")
        fig.colorbar(im, ax=ax, label="rho - rho0  [kg/m$^3$]")
        fig.tight_layout()
        p3 = out_dir / "field_snapshot_m10_40.png"
        fig.savefig(p3, dpi=130)
        plt.close(fig)
        figs.append(("field_snapshot_m10_40.png",
                     "2-D density-perturbation field of the (1,0) standing "
                     "wave at L/dx=40: a single horizontal node line at "
                     "x=L/2, as expected for cos(2 pi x/L)."))
    return figs


def _load_snapshot(mode, n_side, c0, L):
    """Re-run a short snapshot to grab a mid-oscillation field (cheap: 1 period)."""
    m, n = mode
    cfg = Resonance2DConfig(
        n_side=n_side, L=L, rho0=RHO0, c0=c0, gamma=GAMMA, Ma=MA,
        mode=mode, t_end=0.25 / modal_freq_closed_form(c0, L, m, n),
        h_factor=H_FACTOR, cfl=CFL, n_out=11,
    )
    res = run_resonance_2d(cfg)
    # pick the snapshot closest to a quarter period (max velocity, mid-density)
    snaps = res["snapshots"]
    t_q = 0.25 * (1.0 / modal_freq_closed_form(c0, L, m, n))
    best = min(snaps, key=lambda s: abs(s["t"] - t_q))
    return best["x"], best["rho"]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c0", type=float, default=20.0)
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--modes", nargs="+", default=["1", "2"])
    ap.add_argument("--resolutions", nargs="+", type=int, default=[40, 80])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    modes = [parse_mode(t) for t in args.modes]

    print("== SPH-ACOUSTIC-RESONANCE-2D ==")
    print(f"c0={args.c0} L={args.L} modes={modes} resolutions={args.resolutions}")

    # 0) verify the reference (closed form, evaluated in code)
    ref_check = verify_reference(args.c0, args.L, modes)
    print("reference check:", json.dumps(ref_check))

    # 1) run each (mode, resolution)
    results = []
    for mode in modes:
        for n_side in args.resolutions:
            print(f"\n-- mode {mode}  L/dx={n_side} --")
            r = run_one(mode, n_side, args.c0, args.L)
            results.append(r)
            print(f"   f_ref={r['f_ref_Hz']:.6f} Hz  f_got={r['f_got_Hz']:.6f} Hz  "
                  f"rel_err={r['rel_error']*100:.4f}%  pass={r['pass']}  "
                  f"({r['steps']} steps, {r['wall_s']:.1f}s)")

    # 2) verdict: PASS iff every (mode, resolution) is within tolerance
    all_pass = all(r["pass"] for r in results)
    verdict = "PASS" if all_pass else "FAIL"

    # 3) write results.json (zero-hand-copy source of every number)
    results_path = args.out / "results.json"
    slim = [{k: v for k, v in r.items() if k not in ("Pmn_real", "times")}
            for r in results]
    with open(results_path, "w") as f:
        json.dump({
            "code": "SPH-ACOUSTIC-RESONANCE-2D",
            "mission_id": 32137,
            "round": 1,
            "c0": args.c0,
            "L": args.L,
            "rho0": RHO0,
            "gamma": GAMMA,
            "Ma": MA,
            "h_factor": H_FACTOR,
            "cfl": CFL,
            "t_end": T_END,
            "n_out": N_OUT,
            "rel_tol": REL_TOL,
            "reference_check": ref_check,
            "runs": slim,
            "verdict": verdict,
        }, f, indent=2)
    print(f"\nwrote {results_path}")

    # 4) plots
    figs = make_plots(results, args.c0, args.L, args.out)
    for name, cap in figs:
        print(f"figure: {name}")

    # 5) verdict.json
    ref_block = {}
    got_block = {}
    err_block = {}
    for r in results:
        key = f"m{r['mode'][0]}_n{r['mode'][1]}_Ldx{r['n_side']}"
        ref_block[key] = {"value": r["f_ref_Hz"], "unit": "Hz"}
        got_block[key] = {"value": r["f_got_Hz"], "unit": "Hz"}
        err_block[key] = r["rel_error"]
    verdict_path = args.out / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump({
            "mission_id": 32137,
            "round": 1,
            "verdict": verdict,
            "ref": ref_block,
            "got": got_block,
            "rel_error": err_block,
            "tolerance": {"rel_tol": REL_TOL, "quantity": GATE_QUANTITY},
            "repro_cmd": ("PYTHONPATH=src:. python "
                          "benchmarks/SPH-ACOUSTIC-RESONANCE-2D/run.py "
                          f"--c0 {args.c0} --L {args.L} "
                          f"--modes {' '.join(str(m) for m in args.modes)} "
                          f"--resolutions {' '.join(str(x) for x in args.resolutions)}"),
            "artifacts": [
                "benchmarks/SPH-ACOUSTIC-RESONANCE-2D/results.json",
                "benchmarks/SPH-ACOUSTIC-RESONANCE-2D/verdict.json",
            ] + [f"benchmarks/SPH-ACOUSTIC-RESONANCE-2D/{n}" for n, _ in figs],
            "notes": (
                f"{verdict}: measured modal frequencies "
                + ", ".join(f"m{r['mode'][0]}n{r['mode'][1]}@{r['n_side']}: "
                            f"{r['f_got_Hz']:.4f} Hz (ref {r['f_ref_Hz']:.1f}, "
                            f"rel_err {r['rel_error']*100:.3f}%)" for r in results)
                + f". Tolerance {REL_TOL*100:.0f}% on "
                  f"{GATE_QUANTITY}. Reference f_mn=c0*sqrt(m^2+n^2)/L "
                  "evaluated in code (verify_reference); the 2D discrete SPH "
                  "operators (2D cubic-spline kernel re-used from noh2d, Tait "
                  "EOS, RK2 midpoint, periodic minimum-image pairs) reproduce "
                  "the modal spectrum. Frequency measured by non-linear least-"
                  "squares fit of the standing-wave density mode P_mn(t)="
                  "A cos(omega t + phi); zero-crossing spacing reported as an "
                  "independent cross-check."
            ),
        }, f, indent=2)
    print(f"wrote {verdict_path}")
    print(f"\nVERDICT: {verdict}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
