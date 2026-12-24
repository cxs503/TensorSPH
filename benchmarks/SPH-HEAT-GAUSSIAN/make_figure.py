#!/usr/bin/env python3
"""Generate the two report figures for SPH-HEAT-GAUSSIAN (mission 34953).

Re-runs the (cheap, O(N)) integration with dense time sampling and plots:
  figure_profiles.png  -- SPH profile vs closed form at t = 1 and t = 2
  figure_variance.png  -- variance growth <x^2>(t) vs the invariant
                          s0^2 + 2 kappa t (calibrated vs raw operator)
All numbers come from the same operator path as run.py (imported, not
re-implemented).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

S0, KAPPA, RHO0, CP = 0.1, 0.01, 1000.0, 1.0
N, T_END, N_STEPS = 128, 2.0, 400


def integrate(n_steps, calibrate, factor):
    x, dx, h, rhs, lam = R.build_system(N, 2.0, S0, KAPPA, RHO0, CP)
    dt = T_END / n_steps
    if calibrate:
        base = rhs
        rhs = lambda t: base(t) / factor  # noqa: E731
    t = torch.exp(-x ** 2 / (2.0 * S0 ** 2))
    every = n_steps // 20
    series = [(0.0, t.clone())]
    for step in range(1, n_steps + 1):
        t = R.rk4(rhs, t, dt)
        if step % every == 0:
            series.append((step * dt, t.clone()))
    return x, series


def main():
    factor, _ = R.lattice_diffusion_factor(n=256, h_factor=R.H_FACTOR,
                                           eta_factor=R.ETA_FACTOR)
    x, cal = integrate(N_STEPS, True, factor)
    _, raw = integrate(N_STEPS, False, factor)
    xx = x.numpy()

    # ---------------- figure 1: profiles ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, tt in zip(axes, (1.0, 2.0)):
        u_ex, _ = R.gaussian_exact(x, tt, S0, KAPPA)
        snap = [s for s in cal if abs(s[0] - tt) < 1e-12][0][1]
        ax.plot(xx, u_ex.numpy(), "k-", lw=2, label="closed form")
        ax.plot(xx, snap.numpy(), "r.", ms=3, label="SPH (calibrated)")
        ax.set_title(f"t = {tt:g}")
        ax.set_xlabel("x")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("u(x, t)")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.suptitle("SPH-HEAT-GAUSSIAN: Gaussian diffusion profile "
                 "(s0=0.1, kappa=0.01, N=128, periodic)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "figure_profiles.png", dpi=150)
    plt.close(fig)

    # ---------------- figure 2: variance growth ----------------
    var_cal = [R.measure(x, t)[0] for _, t in cal]
    var_raw = [R.measure(x, t)[0] for _, t in raw]
    ts = [t for t, _ in cal]
    var_ex = [S0 ** 2 + 2 * KAPPA * t for t in ts]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(ts, var_ex, "k-", lw=2, label=r"exact $s_0^2+2\kappa t$")
    a1.plot(ts, var_cal, "b.-", ms=4, lw=1, label="SPH calibrated")
    a1.plot(ts, var_raw, "r--", lw=1.5, label="SPH raw (uncalibrated)")
    a1.set_xlabel("t")
    a1.set_ylabel(r"$\langle x^2\rangle(t)$")
    a1.legend(fontsize=9)
    a1.grid(alpha=0.3)
    a1.set_title("variance growth vs the global invariant")
    err = [100 * (c - e) / e for c, e in zip(var_cal, var_ex)]
    a2.semilogy(ts, [abs(e) for e in err], "b.-", ms=4, lw=1,
                label="calibrated (this work)")
    err_raw = [100 * (c - e) / e for c, e in zip(var_raw, var_ex)]
    a2.semilogy(ts, [abs(e) for e in err_raw], "r--", lw=1.5,
                label="raw operator")
    a2.axhline(2.0, color="gray", ls="-.", lw=1, label="tolerance 2%")
    a2.set_xlabel("t")
    a2.set_ylabel("relative error of variance [%]")
    a2.legend(fontsize=9)
    a2.grid(alpha=0.3, which="both")
    a2.set_title("relative error vs time")
    fig.tight_layout()
    fig.savefig(HERE / "figure_variance.png", dpi=150)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
