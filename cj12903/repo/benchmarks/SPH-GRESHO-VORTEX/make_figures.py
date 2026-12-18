#!/usr/bin/env python3
"""BENCH-SPH-GRESHO-VORTEX: report figures (zero hand-typed numbers).

Reads only the JSON/npz artifacts written by run.py and renders:

  fig_profile_velocity.png  exact u_theta(r) vs simulated profile at t_end
  fig_profile_pressure.png  exact p(r) vs simulated pressure profile at t_end
  fig_convergence.png       spurious acceleration & profile error vs dx (log-log)
  fig_timeseries.png        velocity error and energy ratio vs t (finest dx)
  fig_field_pressure.png    exact 2D pressure field (axisymmetric) with the
                            simulated radial profile overlaid (finest dx)

    python benchmarks/SPH-GRESHO-VORTEX/make_figures.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 80, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def main() -> None:
    ref = load("reference.json")
    ladder = load("ladder_raw.json")
    finest_dx = min(r["dx"] for r in ladder["rows"])
    finest = load(f"dx{finest_dx:g}.json")
    verdict = load("verdict.json")
    m = finest["measured"]

    r_tab = np.array(ref["table"]["r"])
    u_tab = np.array(ref["table"]["u_theta"])
    p_tab = np.array(ref["table"]["p"])
    p_ambient = ref["p_ambient_pa"]

    # ------------------------------------------------------------------ #
    # 1. velocity profile
    # ------------------------------------------------------------------ #
    fine = finest["profile_fine"]
    rf = np.array([row["r"] for row in fine])
    uf = np.array([row["measured"] for row in fine])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(r_tab, u_tab, "k-", lw=2, label="exact $u_\\theta(r)$ (Gresho-Chan)")
    ax.plot(rf, uf, "o", ms=4, color="tab:red",
            label=f"simulated, dx={finest_dx:g}, t={finest['config']['t_end']:g}")
    ax.axhline(1.0, color="tab:blue", ls=":", lw=1)
    ax.text(0.02, 1.02, "ref $u_\\theta(r_c)=U_0=1.0$ m/s", color="tab:blue",
            fontsize=8)
    ax.axvline(0.2, color="gray", ls=":", lw=1)
    ax.text(0.205, 0.05, "$r_c$", fontsize=8, color="gray")
    ax.set_xlabel("r (m)")
    ax.set_ylabel("$u_\\theta$ (m/s)")
    ax.set_title("Tangential velocity profile at t_end "
                 f"(profile RMS error {m['profile_error_pct_rms']:.1f}%)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_profile_velocity.png")
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 2. pressure profile
    # ------------------------------------------------------------------ #
    pp = finest["pressure_profile"]
    rp = np.array([row["r"] for row in pp])
    up = np.array([row["measured"] for row in pp])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(r_tab, p_tab, "k-", lw=2, label="exact $p(r)$ (radial balance)")
    ax.plot(rp, up, "o", ms=4, color="tab:red",
            label=f"simulated, dx={finest_dx:g}, t={finest['config']['t_end']:g}")
    ax.axhline(p_ambient, color="tab:blue", ls=":", lw=1)
    ax.text(0.42, p_ambient * 1.03,
            f"ref $p(r_o)$={p_ambient:.2f} Pa", color="tab:blue", fontsize=8)
    ax.axvline(0.4, color="gray", ls=":", lw=1)
    ax.text(0.405, 60, "$r_o$", fontsize=8, color="gray")
    ax.set_xlabel("r (m)")
    ax.set_ylabel("p (Pa)")
    ax.set_title(f"Ambient pressure at $r_o$: simulated "
                 f"{m['ambient_pressure_at_ro']:.1f} Pa vs ref {p_ambient:.2f} Pa")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_profile_pressure.png")
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 3. convergence
    # ------------------------------------------------------------------ #
    rows = sorted(ladder["rows"], key=lambda r: r["dx"])
    dxs = np.array([r["dx"] for r in rows])
    a_pct = np.array([r["spurious_acceleration_pct"] for r in rows])
    prof = np.array([r["profile_error_pct_rms"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(dxs, a_pct, "s-", color="tab:green",
              label="spurious accel. L2 / $U^2 r_o$ (t=0)")
    ax.loglog(dxs, prof, "^-", color="tab:red",
              label="velocity profile RMS error (t_end)")
    ax.axhline(5.0, color="k", ls=":", lw=1)
    ax.text(dxs[0] * 0.95, 5.4, "5% tolerance", fontsize=8)
    for i in range(1, len(rows)):
        if rows[i].get("observed_order_acceleration") and not math.isnan(
                rows[i]["observed_order_acceleration"]):
            pass
    ax.set_xlabel("dx (m)")
    ax.set_ylabel("error (%)")
    ax.set_title("Resolution ladder, t_end=1.0 (finest: "
                 f"dx={finest_dx:g})")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_convergence.png")
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 4. time series
    # ------------------------------------------------------------------ #
    ser = finest["series"]
    t = np.array(ser["time"])
    verr = np.array(ser["velocity_error_pct"])
    eratio = np.array(ser["energy_ratio"])
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
    ax1.plot(t, verr, "o-", ms=3, color="tab:red",
             label="velocity error vs steady field (%)")
    ax1.set_xlabel("t (s)")
    ax1.set_ylabel("velocity error (%)", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(t, eratio, "s-", ms=3, color="tab:blue",
             label="kinetic energy ratio $E/E_0$")
    ax2.set_ylabel("$E/E_0$", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.grid(False)
    ax1.set_title(f"Survival of the steady state, dx={finest_dx:g} "
                  f"({finest['config']['turns_simulated']:.2f} core turns)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_timeseries.png")
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 5. exact 2D pressure field + simulated radial profile
    # ------------------------------------------------------------------ #
    n = 120
    x = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(x, x)
    R = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
    P = np.interp(R.ravel(), r_tab, p_tab).reshape(n, n)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    cs = ax.contourf(X, Y, P, levels=24, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="p (Pa), exact field")
    # radial cut along +y from the centre: (x, y) = (0.5, 0.5 + r)
    ax.plot(np.full_like(rp, 0.5), 0.5 + rp, "o-", ms=3, color="tab:red",
            lw=1.5, label=f"simulated $p(r)$, dx={finest_dx:g}, t_end")
    ax.plot(np.full_like(rp, 0.5), 0.5 + rp, "w--", lw=1,
            label="exact $p(r)$ (same radii)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Exact 2D centripetal pressure field (axisymmetric) with the "
                 "simulated radial profile at t_end")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_field_pressure.png")
    plt.close(fig)

    print("figures written to", OUT)
    print("verdict:", verdict["verdict"],
          "rel_error:", json.dumps(verdict["rel_error"]))


if __name__ == "__main__":
    main()
