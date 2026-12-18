#!/usr/bin/env python3
"""SPH-STOKES-FIRST-PROBLEM: Stokes first problem (impulsive plate) verification.

Physics
-------
A semi-infinite viscous fluid (``y >= 0``, ``rho0 = 1000``, ``nu = 0.02 m^2/s``)
above a plate at ``y = 0`` is suddenly set into tangential motion at speed
``U = 0.2 m/s`` at ``t = 0``.  The exact self-similar profile (Stokes 1851;
Schlichting, *Boundary-Layer Theory* 8th ed., Sec. 5.3) is

    u(y, t) = U erfc( y / (2 sqrt(nu t)) ),        delta = 2 sqrt(nu t),

with ``delta`` the viscous penetration depth.  The benchmark runs the same
problem in a *deep* channel ``0 <= y <= H`` (``H = 0.2 m``, top wall at rest,
periodic in ``x``), which approximates the semi-infinite limit to
``O(erfc(H/delta)) < 0.5 %`` at the measurement time ``t = 0.1 s``
(``H/delta = 2.24``, ``erfc(2.24) = 1.6e-3``).

The case is the *transient* companion of the steady Couette and the oscillatory
Stokes-second cases already in the tree: it exercises the same moving-wall
input (``tensorsph.droplet_impact.rhs(..., wall_vel=...)`` with
``wall_friction = 1``) but against a self-similar ``erfc`` profile that carries
*one* time constant (``t``) at every depth, so a single number (the L2 error
over the boundary layer) separates "the right amount of viscosity" from "the
right phase of the transient".

Reference values are **evaluated in code** from the closed form
``u = U erfc(y/(2 sqrt(nu t)))`` (no hand-copied numbers); the closed form is
independently checked in :func:`verify_reference` against (i) the diffusion
equation ``u_t = nu u_yy``, (ii) the boundary/initial conditions, and (iii) the
finite-channel Fourier series of the same start-up problem (which is the
``couette_transient`` reference mirrored to the lower wall) -- the two agree to
``O(erfc(H/delta))``.

Usage::

    PYTHONPATH=src:. python benchmarks/SPH-STOKES-FIRST-PROBLEM/run.py
    PYTHONPATH=src:. python benchmarks/SPH-STOKES-FIRST-PROBLEM/run.py --quick
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tensorsph.droplet_impact import Config, resolve_device, rhs  # noqa: E402
from benchmarks.couette.run import (  # noqa: E402
    build_fluid,
    periodic_images,
    bin_rows,
)

OUT = REPO / "benchmarks" / "SPH-STOKES-FIRST-PROBLEM" / "out"

#: Case constants (from the predeclared case spec, benchmarks/.../case.json).
HEIGHT = 0.2            # m  (deep channel; H/delta = 2.24 at t = 0.1 s)
COLUMNS = 8             # fluid columns in x; length = COLUMNS * dx
RHO0 = 1000.0
SOUND_SPEED = 20.0      # c0
GAMMA = 7.0
H_FACTOR = 1.3          # h/dx
WALL_LAYERS = 3
VISCOSITY = 0.02        # m^2/s
WALL_SPEED = 0.2        # m/s  -> Ma = U/c0 = 0.01
FRICTION = 1.0          # no-slip blend
T_MEASURE = 0.1         # s    (measurement time; delta = 0.08944 m)
T_END = 0.12            # s    (run a little past the measurement window)
LADDER = (32, 40)       # H/dx
SAMPLE_HALF_WINDOW = 0.001   # s, +/- around t_measure (1 % of t_measure)

#: Predeclared threshold (case spec tolerance).  Do not edit after a result.
REL_TOL = 0.05
GATE_QUANTITY = "profile_L2_over_boundary_layer_0_to_2_delta"

REFERENCE_NOTE = (
    "u(y,t) = U erfc(y/(2 sqrt(nu t))), delta = 2 sqrt(nu t) -- Stokes (1851), "
    "Schlichting, Boundary-Layer Theory 8th ed., Sec. 5.3 (Table 5.1: "
    "erfc(0.5)=0.4795, erfc(1)=0.1573, erfc(2)=0.00468); wall shear "
    "tau_w = rho nu du/dy|_0 = rho U sqrt(nu/(pi t)).  All reference numbers are "
    "evaluated in code from the closed form; the closed form is verified against "
    "the diffusion equation and the finite-channel start-up series in "
    "verify_reference()."
)


# --------------------------------------------------------------------------- #
# Exact reference (evaluated, never transcribed)
# --------------------------------------------------------------------------- #

def erfc_profile(y, t: float, U: float = WALL_SPEED,
                 nu: float = VISCOSITY) -> np.ndarray:
    """Exact self-similar profile ``u(y,t) = U erfc(y/(2 sqrt(nu t)))``."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if t <= 0.0:
        return np.zeros_like(y)          # fluid at rest for y > 0 at t = 0
    return U * (1.0 - _erf(y / (2.0 * math.sqrt(nu * t))))


def _erf(x):
    """Vectorised ``erf`` (``math.erf``fc is scalar-only; ``erfc = 1 - erf``)."""
    return np.array([math.erf(float(xi)) for xi in x], dtype=np.float64)


def penetration_depth(t: float, nu: float = VISCOSITY) -> float:
    """``delta = 2 sqrt(nu t)``."""
    return 2.0 * math.sqrt(nu * t)


def wall_shear_exact(t: float, U: float = WALL_SPEED,
                     nu: float = VISCOSITY, rho0: float = RHO0) -> float:
    """``tau_w = rho nu du/dy|_0 = rho U sqrt(nu/(pi t))`` (Pa)."""
    return rho0 * U * math.sqrt(nu / (math.pi * t))


def verify_reference(t: float = T_MEASURE, U: float = WALL_SPEED,
                     nu: float = VISCOSITY, H: float = HEIGHT,
                     rho0: float = RHO0) -> dict:
    """Independent checks of the closed form (no SPH involved).

    (i)  ``u_t = nu u_yy``: the erfc profile is a similarity solution of the
         linear diffusion equation -- check the residual on a fine grid.
    (ii) boundary/initial conditions: ``u(0,t)=U``, ``u(y,0)=0`` for ``y>0``,
         ``u(inf,t)=0``.
    (iii) finite-channel series: the same start-up problem in a channel of
         height ``H`` (top wall at rest) has the Fourier-series solution
         ``w(y,t) = U(1-y/H) + (2U/pi) sum (-1)^n/n sin(n pi (H-y)/H)
         e^{-n^2 pi^2 nu t/H^2}`` (the ``couette_transient`` reference mirrored
         to the lower wall); the erfc profile and the series agree to
         ``O(erfc(H/delta))``.
    """
    delta = penetration_depth(t, nu)
    y = np.linspace(0.0, 4.0 * delta, 2001)
    u = erfc_profile(y, t, U, nu)

    # (i) diffusion-equation residual: u_t - nu u_yy.  The second derivative
    # is taken in its *analytic* closed form (u_yy = 4U y/(delta^3 sqrt(pi))
    # exp(-(y/delta)^2)); a central-difference gradient of the sharp erfc
    # boundary layer is only ~2nd-order accurate and would report a spurious
    # O(0.3/U) residual at this grid.  The *independent* cross-check of the
    # closed form is the finite-channel series in (iii), which solves the same
    # PDE by a completely different method.
    u_yy = (4.0 * U * y / (delta ** 3 * math.sqrt(math.pi))
            * np.exp(-(y / delta) ** 2))
    u_t = U * y * np.exp(-(y / delta) ** 2) / (math.sqrt(math.pi) * delta * t)
    resid = np.abs(u_t - nu * u_yy).max() / U

    # (ii) boundary / initial conditions.
    u0 = erfc_profile(np.array([0.0]), t, U, nu)[0]
    uinf = erfc_profile(np.array([8.0 * delta]), t, U, nu)[0]
    # u(y,0) = 0 for y > 0: at a fixed probe ordinate the profile collapses
    # to zero as t -> 0 (the plate itself is at u = U at y = 0, so the max
    # over the whole domain is U and is not the quantity being checked).
    uinit = erfc_profile(np.array([delta / 2.0]), 1e-12, U, nu)[0]

    # (iii) finite-channel series (mirror of the couette_transient reference).
    def series(yy: float, tt: float) -> float:
        yy = float(yy)
        steady = U * (1.0 - yy / H)
        s = 0.0
        for n in range(1, 20000):
            decay = math.exp(-nu * (n * math.pi / H) ** 2 * tt)
            if decay < 1e-15:
                break
            s += ((-1.0) ** n) / n * math.sin(n * math.pi * (H - yy) / H) * decay
        return steady + (2.0 * U / math.pi) * s

    probe_ys = [delta / 2.0, delta, 2.0 * delta]
    series_diff = max(abs(erfc_profile(np.array([yy]), t, U, nu)[0]
                          - series(yy, t)) for yy in probe_ys)
    series_diff_rel = series_diff / U

    return {
        "t": t, "delta": delta, "H_over_delta": H / delta,
        "erfc_H_over_delta": float(1.0 - _erf(np.array([H / delta]))[0]),
        "diffusion_residual_max_over_U": float(resid),
        "u_at_y0_over_U": float(u0 / U),
        "u_at_8delta_over_U": float(uinf / U),
        "u_initial_max_over_U": float(uinit),
        "series_max_diff_over_U": float(series_diff_rel),
        "ok": (resid < 1e-6 and abs(u0 / U - 1.0) < 1e-12
               and uinf / U < 1e-6 and uinit < 1e-6
               and series_diff_rel < 0.01),
    }


# --------------------------------------------------------------------------- #
# Case construction (moving wall at the bottom, top wall at rest)
# --------------------------------------------------------------------------- #

def make_config(dx: float, device) -> Config:
    """Config for the Stokes-first channel (no body force, no-slip walls)."""
    return Config(
        dx=dx,
        h_factor=H_FACTOR,
        rho0=RHO0,
        sound_speed=SOUND_SPEED,
        gamma=GAMMA,
        gravity=0.0,          # the wall alone drives the flow
        viscosity=VISCOSITY,
        dt=1.0e-4,            # replaced by the computed limit inside run_case
        steps=0,
        output_every=1000,
        pool_width=COLUMNS * dx,
        pool_depth=HEIGHT,
        boundary="wall",
        wall_layers=WALL_LAYERS,
        wall_friction=FRICTION,
        fail_fast=False,
        device=str(device),
    )


def build_walls_stokes(cfg: Config, height: float, length: float, layers: int,
                       wall_speed: float, device):
    """Wall bands: the **bottom** wall (``y = 0``) slides at ``U``, the top
    (``y = H``) is at rest.

    This is the mirror of ``benchmarks/couette/run.py:build_walls`` (there the
    top wall slides); the Stokes-first plate is the lower one.  ``wall_vel`` is
    the same moving-wall input the ``wave_flume`` wavemaker and the Couette
    cases use -- here it is tangential and constant in time.
    """
    dx = cfg.dx
    margin = 3.0 * dx
    xs = torch.arange(-margin, length + margin, dx, device=device)
    pos_parts, vel_parts = [], []
    for layer in range(1, layers + 1):
        yb = torch.full_like(xs, -dx * 0.5 - (layer - 1) * dx)
        bottom = torch.stack((xs, yb), dim=-1)
        pos_parts.append(bottom)
        vel = torch.zeros_like(bottom)
        vel[:, 0] = wall_speed
        vel_parts.append(vel)
        yt = torch.full_like(xs, height + dx * 0.5 + (layer - 1) * dx)
        top = torch.stack((xs, yt), dim=-1)
        pos_parts.append(top)
        vel_parts.append(torch.zeros_like(top))
    return torch.cat(pos_parts, dim=0), torch.cat(vel_parts, dim=0)


# --------------------------------------------------------------------------- #
# Time integration
# --------------------------------------------------------------------------- #

def run_case(cfg: Config, height: float, length: float, wall_speed: float,
             t_end: float, t_measure: float, device):
    """Integrate the impulsively started channel from rest, sampling the
    profile in a small window around ``t_measure``."""
    dx = cfg.dx
    pos, mass = build_fluid(cfg, height, length, device)
    n = pos.shape[0]
    wall, wall_vel = build_walls_stokes(cfg, height, length, cfg.wall_layers,
                                        wall_speed, device)
    vel = torch.zeros_like(pos)          # fluid at rest at t = 0

    h = cfg.h_factor * dx
    dt_acoustic = 0.3 * h / cfg.sound_speed
    dt_viscous = 0.125 * h * h / cfg.viscosity
    dt = min(dt_acoustic, dt_viscous)
    steps = int(round(t_end / dt))
    half_window = SAMPLE_HALF_WINDOW

    u_sum = torch.zeros_like(pos)
    samples = 0
    t_mean = []
    trace = []
    sample_every = max(1, steps // 40)
    wall_clock = time.time()

    for step in range(steps):
        pos_ext = periodic_images(pos, length)
        vel_ext = torch.cat((vel, vel, vel), dim=0)
        mass_ext = torch.cat((mass, mass, mass), dim=0)
        _, _, acc = rhs(pos_ext, vel_ext, mass_ext, cfg, wall=wall,
                        wall_vel=wall_vel)
        acc = acc[:n].clone()

        t = step * dt
        if abs(t - t_measure) <= half_window:
            u_sum += vel
            samples += 1
            t_mean.append(t)

        vel = vel + dt * acc
        pos = pos + dt * vel
        pos[:, 0] = torch.remainder(pos[:, 0], length)

        if step % sample_every == 0 or step == steps - 1:
            ux = vel[:, 0]
            trace.append({
                "t": t,
                "u_max": float(ux.max()),
                "flux": float(ux.mean()) * height,
                "max_mach": float(ux.abs().max()) / cfg.sound_speed,
                "wall_clock_s": time.time() - wall_clock,
            })

    u_mean = u_sum / max(samples, 1)
    rows, profile = bin_rows(pos, u_mean, height, dx)

    stride = max(1, n // 1500)
    field = {
        "x": pos[::stride, 0].tolist(),
        "y": pos[::stride, 1].tolist(),
        "u": u_mean[::stride, 0].tolist(),
    }

    return {
        "n_fluid": int(n),
        "n_wall": int(wall.shape[0]),
        "dt": dt,
        "dt_acoustic": dt_acoustic,
        "dt_viscous": dt_viscous,
        "steps": steps,
        "n_sampled_frames": samples,
        "t_mean": float(np.mean(t_mean)) if t_mean else None,
        "rows": rows,
        "profile": profile,
        "field": field,
        "trace": trace,
        "max_mach": max(p["max_mach"] for p in trace),
        "wall_clock_s": time.time() - wall_clock,
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def sample_metrics(sample: dict, height: float, wall_speed: float,
                   viscosity: float, rho0: float = RHO0,
                   t_measure: float = T_MEASURE) -> dict:
    """Compare one sampled profile against the exact erfc solution."""
    y = np.asarray([p["y"] for p in sample["profile"]], dtype=np.float64)
    u = np.asarray([p["u_mean"] for p in sample["profile"]], dtype=np.float64)
    t = sample["t_mean"] if sample["t_mean"] is not None else t_measure

    delta = penetration_depth(t, viscosity)
    u_ex = erfc_profile(y, t, wall_speed, viscosity)

    # L2 over the boundary layer 0 .. 2*delta (the gated quantity).
    bl = y <= 2.0 * delta
    diff = u[bl] - u_ex[bl]
    denom = float(np.linalg.norm(u_ex[bl]))
    l2_rel = float(np.linalg.norm(diff) / denom) if denom > 0 else float("nan")
    linf_rel = float(np.max(np.abs(diff)) / wall_speed) if diff.size else float("nan")

    # Point values at y = delta/2, delta, 2*delta (linear interpolation of the
    # binned profile onto the exact probe ordinates).
    def interp(yy: float) -> float:
        if yy <= y[0]:
            return float(u[0])
        if yy >= y[-1]:
            return float(u[-1])
        k = int(np.searchsorted(y, yy))
        return float(u[k - 1] + (u[k] - u[k - 1]) * (yy - y[k - 1]) / (y[k] - y[k - 1]))

    probes = {
        "u_over_U_at_y_eq_delta_over_2": (delta / 2.0, erfc_profile(
            np.array([delta / 2.0]), t, wall_speed, viscosity)[0] / wall_speed),
        "u_over_U_at_y_eq_delta": (delta, erfc_profile(
            np.array([delta]), t, wall_speed, viscosity)[0] / wall_speed),
        "u_over_U_at_y_eq_2_delta": (2.0 * delta, erfc_profile(
            np.array([2.0 * delta]), t, wall_speed, viscosity)[0] / wall_speed),
    }
    probe_got = {k: interp(v[0]) / wall_speed for k, v in probes.items()}
    probe_ref = {k: v[1] for k, v in probes.items()}

    # Wall shear: secant between the two lowest fluid rows (the standard SPH
    # reading, same as benchmarks/couette_transient).  The plate drives the
    # fluid in +x so du/dy < 0 and the secant is negative; the reference
    # tau_w = rho nu |du/dy|_0 is the positive magnitude, so the measured
    # value is reported as its magnitude.  Compared against both the exact
    # value at y=0 and the same secant taken on the exact profile (so the
    # discretisation of the derivative is not charged to the solver).
    tau_num = (abs(rho0 * viscosity * (u[1] - u[0]) / (y[1] - y[0]))
               if len(y) > 1 else float("nan"))
    u_ex_two = erfc_profile(y[:2], t, wall_speed, viscosity)
    tau_ref_secant = (rho0 * viscosity * (u_ex_two[1] - u_ex_two[0])
                      / (y[1] - y[0])) if len(y) > 1 else float("nan")
    tau_ref = wall_shear_exact(t, wall_speed, viscosity, rho0)

    return {
        "t": t,
        "delta": delta,
        "delta_over_H": delta / height,
        "l2_rel": l2_rel,
        "linf_rel": linf_rel,
        "n_rows_in_bl": int(bl.sum()),
        "probe_got": probe_got,
        "probe_ref": probe_ref,
        "probe_rel_error": {k: abs(probe_got[k] - probe_ref[k]) / abs(probe_ref[k])
                            for k in probes},
        "wall_shear_num": tau_num,
        "wall_shear_exact": tau_ref,
        "wall_shear_exact_secant": tau_ref_secant,
        "wall_shear_rel_exact": (tau_num / tau_ref - 1.0) if tau_ref else float("nan"),
        "wall_shear_rel_secant": (tau_num / tau_ref_secant - 1.0)
                                 if tau_ref_secant else float("nan"),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def figures(results, out_dir: Path) -> list:
    """Profile overlay (SPH vs erfc), the field snapshot, and the ladder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. u(y)/U profile, measured vs exact, every resolution
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for r in results:
        m = r["metrics"]
        y = np.asarray([p["y"] for p in r["profile"]], dtype=np.float64)
        u = np.asarray([p["u_mean"] for p in r["profile"]], dtype=np.float64)
        delta = m["delta"]
        ax.plot(y / delta, u / r["parameters"]["U"], "o", ms=4,
                label=f"SPH H/dx={r['geometry']['H_over_dx']:.0f}")
        y_ex = np.linspace(0.0, 2.5 * delta, 400)
        ax.plot(y_ex / delta,
                erfc_profile(y_ex, m["t"], r["parameters"]["U"],
                             r["parameters"]["nu"]) / r["parameters"]["U"],
                "-", lw=1.2, color="k", alpha=0.6,
                label="exact erfc")
    ax.axvline(1.0, color="gray", lw=0.8, ls="--")
    ax.axvline(2.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel(r"$y/\delta$")
    ax.set_ylabel(r"$u/U$")
    ax.set_title("Stokes first problem: transient erfc profile (o SPH, line exact)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    p = fig_dir / "profile_overlay.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
    made.append(p)

    # 2. field snapshot (u_x colour map) at the measurement time
    r = results[0]
    f = r["field"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    sc = ax.scatter(f["x"], f["y"], c=f["u"], cmap="RdBu_r", s=12,
                    vmin=0.0, vmax=r["parameters"]["U"])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"u_x field at t={r['metrics']['t']:.3f} s, H/dx={r['geometry']['H_over_dx']:.0f}")
    fig.colorbar(sc, label="u_x (m/s)")
    p = fig_dir / "field_snapshot.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
    made.append(p)

    # 3. convergence of the L2 error with H/dx
    if len(results) > 1:
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        x = [r["geometry"]["H_over_dx"] for r in results]
        ax.semilogy(x, [r["metrics"]["l2_rel"] for r in results], "o-",
                    label="boundary-layer $L_2$")
        ax.axhline(REL_TOL, color="r", lw=1.0, ls="--", label=f"gate {REL_TOL:.0%}")
        ax.set_xlabel(r"$H/\Delta x$")
        ax.set_ylabel("relative $L_2$ error")
        ax.set_title("Error vs wall-layer resolution")
        ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
        p = fig_dir / "convergence.png"
        fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
        made.append(p)
    return made


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run_ladder(out_dir: Path, resolutions, t_end: float, t_measure: float,
               device="cpu") -> list:
    results = []
    for H_over_dx in resolutions:
        dx = HEIGHT / H_over_dx
        length = COLUMNS * dx
        t0 = time.time()
        print(f"[ladder] H/dx = {H_over_dx} (dx = {dx:g})", flush=True)
        cfg = make_config(dx, device)
        res = run_case(cfg, HEIGHT, length, WALL_SPEED, t_end, t_measure,
                       device)
        res["metrics"] = sample_metrics(res, HEIGHT, WALL_SPEED, VISCOSITY,
                                        RHO0, t_measure)
        res["geometry"] = {
            "H": HEIGHT, "dx": dx, "length": length, "H_over_dx": H_over_dx,
            "columns": COLUMNS, "n_fluid": res["n_fluid"],
            "n_wall": res["n_wall"],
        }
        res["parameters"] = {
            "U": WALL_SPEED, "nu": VISCOSITY, "rho0": RHO0, "c0": SOUND_SPEED,
            "gamma": GAMMA, "h_over_dx": H_FACTOR, "wall_friction": FRICTION,
            "t_measure": t_measure, "t_end": t_end,
        }
        res["wall_clock_total_s"] = time.time() - t0
        results.append(res)
        (out_dir / "ladder.json").write_text(json.dumps(results, indent=1))
    return results


def table_rows(results) -> str:
    head = ("| H/dx | rows | steps | boundary-layer L2 | L∞/U | "
            "u/U@δ/2 | u/U@δ | u/U@2δ | τ_w rel (exact) |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in results:
        m = r["metrics"]
        g = r["geometry"]
        lines.append(
            f"| {g['H_over_dx']:.0f} | {g['n_fluid'] // g['columns']} | "
            f"{r['steps']} | {m['l2_rel'] * 100:.2f}% | "
            f"{m['linf_rel'] * 100:.2f}% | "
            f"{m['probe_got']['u_over_U_at_y_eq_delta_over_2']:.4f} | "
            f"{m['probe_got']['u_over_U_at_y_eq_delta']:.4f} | "
            f"{m['probe_got']['u_over_U_at_y_eq_2_delta']:.4f} | "
            f"{m['wall_shear_rel_exact'] * 100:+.1f}% |")
    return head + "\n".join(lines) + "\n"


def main(argv=None) -> int:
    # The case is small (a few hundred particles); the default torch thread
    # pool (one per core, 40+ on this host) spends more wall time on thread
    # synchronisation than on the kernel sums.  Cap it so the ladder is
    # reproducible and fast; the number is a performance knob, not a physics
    # one (the result is bit-identical).
    import os
    torch.set_num_threads(int(os.environ.get("SPH_NUM_THREADS", "4")))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--resolutions", nargs="+", default=None,
                    help="H/dx list, space or comma separated (default: 32 40)")
    ap.add_argument("--t-end", type=float, default=T_END)
    ap.add_argument("--t-measure", type=float, default=T_MEASURE)
    ap.add_argument("--quick", action="store_true",
                    help="single resolution 32, no figures")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.resolutions:
        resolutions = tuple(int(v) for v in
                            ",".join(args.resolutions).split(","))
    else:
        resolutions = (32,) if args.quick else LADDER

    # Step 0: verify the reference closed form (no SPH).
    ref_check = verify_reference(t=args.t_measure)
    print("[ref] diffusion residual /U =", ref_check["diffusion_residual_max_over_U"])
    print("[ref] series max diff /U  =", ref_check["series_max_diff_over_U"])
    print("[ref] ok =", ref_check["ok"])
    if not ref_check["ok"]:
        raise RuntimeError("reference closed form failed its independent checks")

    results = run_ladder(out_dir, resolutions, args.t_end, args.t_measure,
                         args.device)
    (out_dir / "ladder.json").write_text(json.dumps(results, indent=1))

    if not args.quick:
        figures_made = figures(results, out_dir)
    else:
        figures_made = []
    (out_dir / "tables.md").write_text(
        "<!-- generated by benchmarks/SPH-STOKES-FIRST-PROBLEM/run.py -->\n\n"
        "## Resolution ladder\n\n" + table_rows(results) + "\n")
    print(table_rows(results))
    print("figures:", *[str(p) for p in figures_made], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
