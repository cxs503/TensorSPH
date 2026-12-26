"""Generate the density-profile figure for SPH-1D-CONTACT-DISCONTINUITY (m35326).

Plots the SPH density profile at T=1.0 against the exact piecewise-constant
Riemann solution, plus a zoom on the contact region.  Zero hand-copying: all
numbers are read from the live simulation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorsph.compressible.sod import SodSPHConfig, run_sod_sph
from run import (X_LEFT, X_RIGHT, RHO_L, RHO_R, P0, U0, GAMMA, X_CONTACT_0,
                 T_END, find_contact_position)


def exact_rho(x, x_c):
    """Exact piecewise-constant density for the contact Riemann problem."""
    return np.where(x < x_c, RHO_L, RHO_R)


def main():
    cfg = SodSPHConfig(
        n_particles=100, x_left=X_LEFT, x_right=X_RIGHT, x_diaphragm=X_CONTACT_0,
        gamma=GAMMA, rho_L=RHO_L, p_L=P0, u_L=U0, rho_R=RHO_R, p_R=P0, u_R=U0,
        t_end=T_END, h_factor=2.5, init_smoothing=1.5, alpha_av=1.0, beta_av=2.0,
        eta2=0.01, alpha_u=0.0, cfl=0.15, pressure_form="arithmetic",
        max_steps=400000, v_wall_L=U0, v_wall_R=U0,
    )
    res = run_sod_sph(cfg, output_times=[T_END])
    s = res["snapshots"][-1]
    x, rho = s["x"], s["rho"]
    # keep only the clean (non-escaped) particles for the plot
    keep = np.abs(x) <= 10.0
    x, rho = x[keep], rho[keep]
    order = np.argsort(x)
    x, rho = x[order], rho[order]

    x_c_sph = find_contact_position(x, rho, 0.5 * (RHO_L + RHO_R))
    x_c_ref = X_CONTACT_0 + U0 * T_END

    xg = np.linspace(X_LEFT, X_RIGHT, 2000)
    rho_exact = exact_rho(xg, x_c_ref)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    # left: full domain
    ax1.plot(xg, rho_exact, "k-", lw=2, label="exact (piecewise const.)")
    ax1.plot(x, rho, "r.", ms=4, label="SPH (res=100, clean particles)")
    ax1.axvline(x_c_ref, color="b", ls="--", lw=1, label=f"exact contact x={x_c_ref:.2f}")
    ax1.axvline(x_c_sph, color="g", ls=":", lw=1.5, label=f"SPH contact x={x_c_sph:.3f}")
    ax1.set_xlabel("x")
    ax1.set_ylabel("rho")
    ax1.set_title(f"rho(x) at T={T_END}  (domain [{X_LEFT},{X_RIGHT}])")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    # right: zoom on the contact
    zm = (x > x_c_ref - 1.0) & (x < x_c_ref + 1.0)
    xg2 = np.linspace(x_c_ref - 1.0, x_c_ref + 1.0, 1000)
    ax2.plot(xg2, exact_rho(xg2, x_c_ref), "k-", lw=2, label="exact")
    ax2.plot(x[zm], rho[zm], "r.", ms=5, label="SPH")
    ax2.axvline(x_c_ref, color="b", ls="--", lw=1, label=f"exact x={x_c_ref:.2f}")
    ax2.axvline(x_c_sph, color="g", ls=":", lw=1.5, label=f"SPH x={x_c_sph:.3f}")
    ax2.set_xlabel("x")
    ax2.set_ylabel("rho")
    ax2.set_title("zoom on the contact (rho 1.0 -> 2.0)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = HERE / "fig_density_profile.png"
    fig.savefig(out, dpi=130)
    print(f"figure -> {out}")
    print(f"x_contact_sph={x_c_sph:.6f}  x_contact_ref={x_c_ref:.6f}  "
          f"rel_err={abs(x_c_sph-x_c_ref)/abs(x_c_ref):.3e}")


if __name__ == "__main__":
    main()
