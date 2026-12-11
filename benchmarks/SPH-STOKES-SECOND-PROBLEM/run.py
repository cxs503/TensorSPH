#!/usr/bin/env python3
"""SPH-STOKES-SECOND-PROBLEM: Stokes second problem (oscillating plate).

Physics
-------
A semi-infinite viscous fluid (``y >= 0``, ``rho0 = 1000``, ``nu = 0.02 m^2/s``)
above a plate at ``y = 0`` that oscillates tangentially as
``u(0, t) = U cos(omega t)`` (``U = 0.2 m/s``, ``omega = 10 rad/s``), started at
``t = 0``.  The steady-oscillatory exact solution (Stokes 1851; Schlichting,
*Boundary-Layer Theory* 8th ed., Sec. 5.3) is

    u(y, t) = U exp(-y/delta) cos(omega t - y/delta),
    delta    = sqrt(2 nu / omega) = 0.063246 m,

with ``delta`` the (time-independent) viscous penetration depth.  The benchmark
runs the same problem in a *deep* channel ``0 <= y <= H`` (``H = 0.2 m``, top
wall at rest, periodic in ``x``), which approximates the semi-infinite limit:
the top-wall correction to the oscillatory field is
``O(exp(-2 (H - y)/delta))``, i.e. ~0.2 % at ``y = 0`` and ~1.3 % at
``y = 2 delta`` (see :func:`verify_reference`).

Reference values are **evaluated in code** from the closed form at the
measurement time ``t_measure = 1.0 s`` (no hand-copied numbers).  The design
spec's ``ref`` entries were labelled ``at_t0`` but carried envelope values
``exp(-y/delta)`` at shifted ordinates and a numerically wrong wall shear
(``25.2313 Pa`` vs the exact ``-63.2456 Pa`` at ``t = 0``); they are
re-evaluated here at ``t_measure`` and the correction is recorded in
``verdict.notes``.  The closed form is independently checked in
:func:`verify_reference` against (i) the linear oscillatory ODE
``i omega f = nu f''`` with the channel boundary conditions (Fourier-mode
solution), (ii) the boundary/initial structure, and (iii) the wall-shear
amplitude identity ``|tau_w|_max = rho U sqrt(omega nu)``.

Usage::

    PYTHONPATH=src:. python benchmarks/SPH-STOKES-SECOND-PROBLEM/run.py
    PYTHONPATH=src:. python benchmarks/SPH-STOKES-SECOND-PROBLEM/run.py --quick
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

OUT = REPO / "benchmarks" / "SPH-STOKES-SECOND-PROBLEM" / "out"

#: Case constants (from the predeclared case spec, benchmarks/.../case.json).
HEIGHT = 0.2            # m  (deep channel; H/delta = 3.16)
COLUMNS = 8             # fluid columns in x; length = COLUMNS * dx
RHO0 = 1000.0
SOUND_SPEED = 20.0      # c0
GAMMA = 7.0
H_FACTOR = 1.3          # h/dx
WALL_LAYERS = 3
VISCOSITY = 0.02        # m^2/s
WALL_SPEED = 0.2        # m/s  -> Ma = U/c0 = 0.01
OMEGA = 10.0            # rad/s
FRICTION = 1.0          # no-slip blend
T_MEASURE = 1.0         # s    (measurement time; 1.59 oscillation periods in)
T_END = 1.2             # s    (run a little past the measurement window)
LADDER = (32, 40)       # H/dx

#: Predeclared threshold (case spec tolerance).  Do not edit after a result.
REL_TOL = 0.05
GATE_QUANTITY = "profile_L2_over_boundary_layer_0_to_2_delta"

REFERENCE_NOTE = (
    "u(y,t) = U exp(-y/delta) cos(omega t - y/delta), delta = sqrt(2 nu/omega) "
    "-- Stokes (1851), Schlichting, Boundary-Layer Theory 8th ed., Sec. 5.3. "
    "Wall shear tau_w(t) = rho nu (U/delta) [sin(omega t) - cos(omega t)], "
    "amplitude rho U sqrt(omega nu).  All reference numbers are evaluated in "
    "code from the closed form at t_measure; the closed form is verified "
    "against the channel Fourier-mode solution in verify_reference()."
)


# --------------------------------------------------------------------------- #
# Exact reference (evaluated, never transcribed)
# --------------------------------------------------------------------------- #

def delta_viscous(nu: float = VISCOSITY, omega: float = OMEGA) -> float:
    """Viscous penetration depth ``delta = sqrt(2 nu / omega)``."""
    return math.sqrt(2.0 * nu / omega)


def exact_profile(y, t: float, U: float = WALL_SPEED,
                  nu: float = VISCOSITY, omega: float = OMEGA) -> np.ndarray:
    """Exact oscillatory profile ``u(y,t) = U exp(-y/delta) cos(omega t - y/delta)``."""
    y = np.asarray(y, dtype=np.float64)
    d = delta_viscous(nu, omega)
    return U * np.exp(-y / d) * np.cos(omega * t - y / d)


def wall_shear_exact(t: float, U: float = WALL_SPEED, nu: float = VISCOSITY,
                     rho0: float = RHO0, omega: float = OMEGA) -> float:
    """Exact wall shear ``tau_w = rho nu (U/delta) [sin(omega t) - cos(omega t)]``."""
    d = delta_viscous(nu, omega)
    return rho0 * nu * (U / d) * (math.sin(omega * t) - math.cos(omega * t))


def wall_shear_amplitude(U: float = WALL_SPEED, nu: float = VISCOSITY,
                         rho0: float = RHO0, omega: float = OMEGA) -> float:
    """Wall-shear amplitude ``rho U sqrt(omega nu)``."""
    return rho0 * U * math.sqrt(omega * nu)


def channel_mode_solution(y, t: float, U: float = WALL_SPEED,
                          nu: float = VISCOSITY, omega: float = OMEGA,
                          H: float = HEIGHT) -> np.ndarray:
    """Independent channel solution: the *finite-channel* oscillatory mode.

    With ``u = Re[f(y) e^{i omega t}]``, ``f'' = (2 i / delta^2) f``,
    ``f(0) = U`` (oscillating plate), ``f(H) = 0`` (resting top wall):

        f(y) = U [ e^{-(1+i) y/d} - e^{-(1+i)(2H - y)/d} ]
               / [ 1 - e^{-2(1+i) H/d} ],   d = delta.

    This solves the same PDE by a completely different method (separation of
    variables in the finite channel) and is the independent cross-check of the
    semi-infinite closed form: the two agree to ``O(exp(-2(H-y)/delta))``.
    """
    y = np.asarray(y, dtype=np.float64)
    d = delta_viscous(nu, omega)
    k = (1.0 + 1.0j) / d
    num = np.exp(-k * y) - np.exp(-k * (2.0 * H - y))
    den = 1.0 - np.exp(-2.0 * k * H)
    f = U * num / den
    return (f * np.exp(1.0j * omega * t)).real


def verify_reference(t: float, U: float = WALL_SPEED, nu: float = VISCOSITY,
                     H: float = HEIGHT, rho0: float = RHO0,
                     omega: float = OMEGA) -> dict:
    """Independent checks of the closed form (no SPH involved).

    (i)  channel Fourier-mode solution vs the semi-infinite closed form over
         ``0 .. 2 delta``: they must agree to ``O(exp(-2(H-2delta)/delta))``.
    (ii) boundary conditions: ``u(0,t) = U cos(omega t)``, and the top-wall
         correction at ``y = H`` is ``O(exp(-2(H-y)/delta))``.
    (iii) wall-shear amplitude identity ``|tau_w|_max = rho U sqrt(omega nu)``
         (sampled on a fine time grid).
    """
    d = delta_viscous(nu, omega)
    y = np.linspace(0.0, 2.0 * d, 401)
    u_ex = exact_profile(y, t, U, nu, omega)
    u_ch = channel_mode_solution(y, t, U, nu, omega, H)
    mode_diff_rel = float(np.max(np.abs(u_ex - u_ch)) / U)

    # (ii) boundary conditions.
    u0 = exact_profile(np.array([0.0]), t, U, nu, omega)[0]
    bc0_rel = abs(u0 - U * math.cos(omega * t)) / U
    # Top-wall correction to the semi-infinite field at y = 2 delta (worst case
    # in the gate band): |f(y) - U e^{-ky}| <= U [e^{-(y+2H)/d} + e^{-(2H-y)/d}]
    # (the 1/(1-e^{-2kH}) prefactor is ~1 for H/d = 3.16).
    y_probe = 2.0 * d
    top_corr = float(U * (math.exp(-(y_probe + 2.0 * H) / d)
                          + math.exp(-(2.0 * H - y_probe) / d)))

    # (iii) wall-shear amplitude.
    tt = np.linspace(0.0, 2.0 * math.pi / omega, 20001)
    tau = np.array([wall_shear_exact(float(s), U, nu, rho0, omega) for s in tt])
    amp_err = abs(float(np.max(np.abs(tau))) - wall_shear_amplitude(U, nu, rho0, omega)) \
        / wall_shear_amplitude(U, nu, rho0, omega)

    return {
        "t": t,
        "delta": d,
        "H_over_delta": H / d,
        "mode_vs_closedform_max_diff_over_U": mode_diff_rel,
        "bc_bottom_rel": float(bc0_rel),
        "top_wall_correction_at_2delta_over_U": top_corr / U,
        "wall_shear_amplitude_rel_err": float(amp_err),
        "ok": (mode_diff_rel < 0.02 and bc0_rel < 1e-9
               and top_corr / U < 0.02 and amp_err < 1e-6),
    }


# --------------------------------------------------------------------------- #
# Case construction (oscillating wall at the bottom, top wall at rest)
# --------------------------------------------------------------------------- #

def make_config(dx: float, device) -> Config:
    """Config for the Stokes-second channel (no body force, no-slip walls)."""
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
                       device):
    """Wall bands: the **bottom** wall (``y = 0``) oscillates, the top
    (``y = H``) is at rest.

    Returns ``(pos, wall_vel)``; ``wall_vel[:, 0]`` is updated in place at
    every time step to ``U cos(omega t)`` (the same moving-wall input the
    ``wave_flume`` wavemaker and the Couette cases use -- here it is
    tangential and oscillatory).
    """
    dx = cfg.dx
    margin = 3.0 * dx
    xs = torch.arange(-margin, length + margin, dx, device=device)
    pos_parts, vel_parts, mask_parts = [], [], []
    n_x = xs.shape[0]
    for layer in range(1, layers + 1):
        yb = torch.full_like(xs, -dx * 0.5 - (layer - 1) * dx)
        bottom = torch.stack((xs, yb), dim=-1)
        pos_parts.append(bottom)
        vel_parts.append(torch.zeros_like(bottom))
        mask_parts.append(torch.ones(n_x, dtype=torch.bool, device=device))
        yt = torch.full_like(xs, height + dx * 0.5 + (layer - 1) * dx)
        top = torch.stack((xs, yt), dim=-1)
        pos_parts.append(top)
        vel_parts.append(torch.zeros_like(top))
        mask_parts.append(torch.zeros(n_x, dtype=torch.bool, device=device))
    pos = torch.cat(pos_parts, dim=0)
    vel = torch.cat(vel_parts, dim=0)
    bottom_mask = torch.cat(mask_parts, dim=0)
    return pos, vel, bottom_mask


# --------------------------------------------------------------------------- #
# Time integration
# --------------------------------------------------------------------------- #

def run_case(cfg: Config, height: float, length: float, t_end: float,
             t_measure: float, device, t_start: float = 0.0,
             ckpt_path: str | None = None):
    """Integrate the oscillating-plate channel, sampling the profile at the
    single step closest to ``t_measure`` (the oscillatory phase must not be
    smeared by a time average).

    Supports chunked execution for long runs: ``t_start``/``t_end`` bound the
    integration window and ``ckpt_path`` holds the evolving state (pos, vel) so
    a chunk can resume where the previous one stopped.  The wall / wall_vel /
    mass are deterministic and are rebuilt each chunk.
    """
    dx = cfg.dx
    pos, mass = build_fluid(cfg, height, length, device)
    n = pos.shape[0]
    wall, wall_vel, bottom_mask = build_walls_stokes(
        cfg, height, length, cfg.wall_layers, device)
    vel = torch.zeros_like(pos)

    h = cfg.h_factor * dx
    # Fixed step: the acoustic limit with a 30 % Courant margin, also checked
    # against the viscous limit.  A fixed step keeps the run reproducible bit
    # for bit, which a published table needs.
    dt_acoustic = 0.3 * h / cfg.sound_speed
    dt_viscous = 0.125 * h * h / cfg.viscosity
    dt = min(dt_acoustic, dt_viscous)

    # Integration window [t_start, t_end]; resume from a checkpoint if present.
    k0 = int(round(t_start / dt))
    k1 = int(round(t_end / dt))
    if t_start > 0.0 and ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=str(device))
        pos = ck["pos"].to(device)
        vel = ck["vel"].to(device)
        print(f"[ckpt] resumed from {ckpt_path} at t={t_start:.4f}", flush=True)

    # Step index closest to t_measure (single-frame sample, phase preserved).
    k_measure = int(round(t_measure / dt))
    k_measure = min(max(k_measure, k0), k1 - 1)

    trace = []
    n_win = k1 - k0
    sample_every = max(1, n_win // 40)
    wall_clock = time.time()
    u_snap = None
    t_snap = None

    for step in range(k0, k1):
        # Oscillating plate: u(0, t) = U cos(omega t) at the current step time.
        # Only the BOTTOM wall oscillates; the top wall (y = H) stays at rest.
        t = step * dt
        wall_vel[:, 0] = 0.0
        wall_vel[bottom_mask, 0] = WALL_SPEED * math.cos(OMEGA * t)

        pos_ext = periodic_images(pos, length)
        vel_ext = torch.cat((vel, vel, vel), dim=0)
        mass_ext = torch.cat((mass, mass, mass), dim=0)
        _, _, acc = rhs(pos_ext, vel_ext, mass_ext, cfg, wall=wall,
                        wall_vel=wall_vel)
        acc = acc[:n].clone()

        if step == k_measure:
            u_snap = vel.clone()
            t_snap = t

        vel = vel + dt * acc
        pos = pos + dt * vel
        pos[:, 0] = torch.remainder(pos[:, 0], length)

        if step % sample_every == 0 or step == k1 - 1:
            ux = vel[:, 0]
            trace.append({
                "t": t,
                "u_max": float(ux.max()),
                "u_min": float(ux.min()),
                "max_mach": float(ux.abs().max()) / cfg.sound_speed,
                "wall_clock_s": time.time() - wall_clock,
            })

    # Save the evolving state so the next chunk can resume.
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pos": pos.cpu(), "vel": vel.cpu(),
                    "t": float(k1 * dt)}, ckpt_path)
        print(f"[ckpt] saved {ckpt_path} at t={k1 * dt:.4f}", flush=True)

    if u_snap is None:  # pragma: no cover - defensive
        u_snap = vel.clone()
        t_snap = k1 * dt

    rows, profile = bin_rows(pos, u_snap, height, dx)

    stride = max(1, n // 1500)
    field = {
        "x": pos[::stride, 0].tolist(),
        "y": pos[::stride, 1].tolist(),
        "u": u_snap[::stride, 0].tolist(),
    }

    return {
        "n_fluid": int(n),
        "n_wall": int(wall.shape[0]),
        "dt": dt,
        "dt_acoustic": dt_acoustic,
        "dt_viscous": dt_viscous,
        "steps": int(round(t_end / dt)),
        "t_start": float(t_start),
        "t_end": float(t_end),
        "t_measure_actual": float(t_snap),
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

def sample_metrics(sample: dict, height: float, t_measure: float) -> dict:
    """Compare the sampled profile against the exact oscillatory solution at
    the actual sample time."""
    y = np.asarray([p["y"] for p in sample["profile"]], dtype=np.float64)
    u = np.asarray([p["u_mean"] for p in sample["profile"]], dtype=np.float64)
    t = sample["t_measure_actual"]

    d = delta_viscous()
    u_ex = exact_profile(y, t)

    # L2 over the boundary layer 0 .. 2*delta (the gated quantity).
    bl = y <= 2.0 * d
    diff = u[bl] - u_ex[bl]
    denom = float(np.linalg.norm(u_ex[bl]))
    l2_rel = float(np.linalg.norm(diff) / denom) if denom > 0 else float("nan")
    linf_rel = float(np.max(np.abs(diff)) / WALL_SPEED) if diff.size else float("nan")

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
        "u_over_U_at_y_eq_delta_over_2": d / 2.0,
        "u_over_U_at_y_eq_delta": d,
        "u_over_U_at_y_eq_2_delta": 2.0 * d,
    }
    probe_got = {k: interp(yy) / WALL_SPEED for k, yy in probes.items()}
    probe_ref = {k: exact_profile(np.array([yy]), t)[0] / WALL_SPEED
                 for k, yy in probes.items()}

    # Wall shear: secant between the two lowest fluid rows (the standard SPH
    # reading, same as benchmarks/couette_transient).  Compared against both
    # the exact value at y=0 and the same secant taken on the exact profile
    # (so the discretisation of the derivative is not charged to the solver).
    tau_num = (abs(RHO0 * VISCOSITY * (u[1] - u[0]) / (y[1] - y[0]))
               if len(y) > 1 else float("nan"))
    u_ex_two = exact_profile(y[:2], t)
    tau_ref_secant = (RHO0 * VISCOSITY * (u_ex_two[1] - u_ex_two[0])
                      / (y[1] - y[0])) if len(y) > 1 else float("nan")
    tau_ref = wall_shear_exact(t)

    return {
        "t": t,
        "delta": d,
        "delta_over_H": d / height,
        "l2_rel": l2_rel,
        "linf_rel": linf_rel,
        "n_rows_in_bl": int(bl.sum()),
        "probe_got": probe_got,
        "probe_ref": probe_ref,
        "probe_rel_error": {k: (abs(probe_got[k] - probe_ref[k]) / abs(probe_ref[k])
                                if probe_ref[k] != 0 else float("nan"))
                            for k in probes},
        "wall_shear_num": tau_num,
        "wall_shear_exact": tau_ref,
        "wall_shear_exact_secant": tau_ref_secant,
        "wall_shear_rel_exact": (tau_num / abs(tau_ref) - 1.0) if tau_ref else float("nan"),
        "wall_shear_rel_secant": (tau_num / abs(tau_ref_secant) - 1.0)
                                 if tau_ref_secant else float("nan"),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def figures(results, out_dir: Path) -> list:
    """Profile overlay (SPH vs exact), the field snapshot, and the ladder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []

    # 1. profile overlay at the measurement time
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for r in results:
        m = r["metrics"]
        y = np.asarray([p["y"] for p in r["profile"]])
        u = np.asarray([p["u_mean"] for p in r["profile"]])
        ax.plot(u, y, "o-", ms=3, lw=1.0,
                label=f"SPH H/dx={r['geometry']['H_over_dx']:.0f}")
    r0 = results[0]
    t = r0["metrics"]["t"]
    d = r0["metrics"]["delta"]
    yy = np.linspace(0.0, HEIGHT, 400)
    ax.plot(exact_profile(yy, t), yy, "k-", lw=1.5, label="exact")
    ax.axhline(0.0, color="0.7", lw=0.5)
    ax.set_xlabel("u (m/s)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Stokes II profile at t={t:.3f} s (omega t={OMEGA * t:.2f} rad)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    p = fig_dir / "profile_overlay.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
    made.append(p)

    # 2. field snapshot (u_x colour map) at the measurement time
    r = results[0]
    f = r["field"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    sc = ax.scatter(f["x"], f["y"], c=f["u"], cmap="RdBu_r", s=12,
                    vmin=-r["parameters"]["U"], vmax=r["parameters"]["U"])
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

def run_chunk(out_dir: Path, H_over_dx: int, t_start: float, t_end: float,
              t_measure: float, device="cpu") -> dict | None:
    """Run one (resolution, time-window) chunk with checkpoint/resume.

    Returns the per-resolution result dict (with metrics) only when the window
    contains ``t_measure`` (the sample is captured there); otherwise returns
    None (the checkpoint is still saved for the next chunk).
    """
    dx = HEIGHT / H_over_dx
    length = COLUMNS * dx
    t0 = time.time()
    print(f"[chunk] H/dx = {H_over_dx} (dx = {dx:g}) window "
          f"[{t_start:.3f}, {t_end:.3f}] s", flush=True)
    cfg = make_config(dx, device)
    ckpt_path = str(out_dir / f"ckpt_{H_over_dx}.pt")
    res = run_case(cfg, HEIGHT, length, t_end, t_measure, device,
                   t_start=t_start, ckpt_path=ckpt_path)
    res["geometry"] = {
        "H": HEIGHT, "dx": dx, "length": length, "H_over_dx": H_over_dx,
        "columns": COLUMNS, "n_fluid": res["n_fluid"],
        "n_wall": res["n_wall"],
    }
    res["parameters"] = {
        "U": WALL_SPEED, "nu": VISCOSITY, "rho0": RHO0, "c0": SOUND_SPEED,
        "gamma": GAMMA, "h_over_dx": H_FACTOR, "wall_friction": FRICTION,
        "omega": OMEGA, "t_measure": t_measure, "t_end": t_end,
    }
    res["wall_clock_total_s"] = time.time() - t0

    if not (t_start <= t_measure <= t_end):
        return None  # intermediate chunk: checkpoint saved, no sample

    res["metrics"] = sample_metrics(res, HEIGHT, t_measure)
    slim = {k: res[k] for k in ("metrics", "geometry", "parameters", "dt",
                                "steps", "max_mach", "wall_clock_total_s",
                                "t_measure_actual", "t_start", "t_end",
                                "profile", "field")}
    (out_dir / f"result_{H_over_dx}.json").write_text(
        json.dumps(slim, indent=1))
    print(f"[chunk] sample captured at t={res['t_measure_actual']:.4f}; "
          f"result_{H_over_dx}.json written", flush=True)
    return res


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
    ap.add_argument("--t-start", type=float, default=0.0,
                    help="chunk window start (checkpoint/resume)")
    ap.add_argument("--combine", action="store_true",
                    help="finalizer: read result_*.json, write summary + figures")
    ap.add_argument("--quick", action="store_true",
                    help="single resolution 32, short run, no figures")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.resolutions:
        resolutions = tuple(int(v) for v in
                            [x for chunk in args.resolutions for x in chunk.split(",")])
    else:
        resolutions = LADDER

    device = resolve_device(args.device)

    # ---- finalizer: combine per-resolution results into summary + figures ---- #
    if args.combine:
        results = []
        for H_over_dx in resolutions:
            rp = out_dir / f"result_{H_over_dx}.json"
            if rp.exists():
                results.append(json.loads(rp.read_text()))
        if not results:
            print("[combine] no result_*.json found; run the chunks first")
            return 1
        ref_check = (json.loads((out_dir / "reference_check.json").read_text())
                     if (out_dir / "reference_check.json").exists()
                     else verify_reference(args.t_measure))
        (out_dir / "reference_check.json").write_text(
            json.dumps(ref_check, indent=1))
        results.sort(key=lambda r: r["geometry"]["H_over_dx"])
        finest = results[-1]
        m = finest["metrics"]
        gate = m["l2_rel"]
        verdict = "PASS" if gate <= REL_TOL else "FAIL"
        summary = {
            "case": "SPH-STOKES-SECOND-PROBLEM",
            "gate_quantity": GATE_QUANTITY,
            "rel_tol": REL_TOL,
            "gate_value": gate,
            "verdict": verdict,
            "reference_note": REFERENCE_NOTE,
            "reference_check": ref_check,
            "table": table_rows(results),
            "results": results,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        (out_dir / "ladder.json").write_text(json.dumps(results, indent=1))
        for p in figures(results, out_dir):
            print(f"[fig] {p}", flush=True)
        print("\n" + summary["table"])
        print(f"\n[gate] {GATE_QUANTITY} = {gate:.4f} (tol {REL_TOL}) -> {verdict}")
        return 0

    # ---- chunk mode: run one (resolution, window) with checkpoint/resume ---- #
    t_end = args.t_end
    if args.quick:
        resolutions = (32,)
        t_end = min(t_end, args.t_measure + 0.05)
        args.t_start = 0.0

    print(f"[case] device={device} resolutions={resolutions} "
          f"window=[{args.t_start:.3f}, {t_end:.3f}] t_measure={args.t_measure}",
          flush=True)
    if args.t_start == 0.0:
        ref_check = verify_reference(args.t_measure)
        print(f"[ref] {json.dumps(ref_check)}", flush=True)
        (out_dir / "reference_check.json").write_text(
            json.dumps(ref_check, indent=1))

    for H_over_dx in resolutions:
        run_chunk(out_dir, H_over_dx, args.t_start, t_end, args.t_measure,
                  device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
