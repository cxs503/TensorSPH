"""SPH-1D-CONTACT-DISCONTINUITY benchmark (round 3, m35326).

Physics
-------
1-D Euler, ideal gas (gamma=1.4). Two states with EQUAL pressure and EQUAL
velocity but DIFFERENT density:

    (rho, u, p) = (rho_L, u0, p0)   for x < x_contact_0
    (rho, u, p) = (rho_R, u0, p0)   for x > x_contact_0

This is a pure contact discontinuity (no shock, no rarefaction).  The exact
Riemann solution (LeVeque 2002, Ch.4; Toro 1999, Ch.4) is:

    * the contact surface translates at the common velocity u0,
    * each density stays piecewise constant (rho_L left, rho_R right),
    * pressure and velocity stay uniform (p0, u0) everywhere.

Reference quantities (dimensionless):
    contact_speed            = u0 = 1.0
    contact_position_at_t_T  = x_contact_0 + u0*T = 0.0 + 1.0*1.0 = 1.0

Tolerance: rel_tol = 0.02 on contact_position_at_t_T.

Domain / wall note (deviation from spec, documented)
----------------------------------------------------
The spec lists domain [-1, 1], but the contact reaches x = 1.0 at T = 1.0, so
the right state (rho_R = 2.0, which lives at x > x_contact) would be truncated
by the right wall.  We therefore use a larger domain with Galilean-invariant
moving walls (v_wall = u0): in the frame moving at u0 the fluid and walls are
at rest, so the walls exert zero artificial force and the contact translates
rigidly at u0.  The reference value is unchanged (contact at x = 1.0 at
T = 1.0).

Domain size is a *stability* parameter for this solver: with the same
particle count, a smaller domain gives a smaller absolute smoothing length
h = 2.5 dx, and the contact discontinuity then blows up (particles escape to
| x | ~ 1e6) before T = 1.0.  The domain [-5, 5] (h = 0.25 at res = 100) is
the smallest symmetric domain tested that runs cleanly to T = 1.0.  This
domain-size sensitivity is a solver robustness issue, recorded as friction;
it does not change the reference value.

Contact-position measurement
----------------------------
The contact position is the location where the density equals the midpoint
(rho_L + rho_R) / 2, found by linear interpolation around the steepest
gradient.  For a smooth sigmoidal transition this is the transition centre,
i.e. the contact position.  (The raw argmax |drho/dx| is biased by up to one
grid spacing because the gradient peak is symmetric; the midpoint is not.)

Usage:
    python benchmarks/SPH-1D-CONTACT-DISCONTINUITY/run.py [--T T] [--res N]
                                                          [--h-factor H]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Use the local src tree, not any editable install.
_LOCAL_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _LOCAL_SRC not in sys.path:
    sys.path.insert(0, _LOCAL_SRC)

import numpy as np

from tensorsph.compressible.sod import SodSPHConfig, run_sod_sph

# --- spec parameters (from case.json) -------------------------------------
T_END = 1.0
P0 = 1.0
U0 = 1.0
GAMMA = 1.4
RHO_L = 1.0
RHO_R = 2.0
X_CONTACT_0 = 0.0
REL_TOL = 0.02
# Domain large enough to contain both states at T=T_END (contact at x=1.0,
# right state at x>1.0) AND stable for this solver (see module docstring).
X_LEFT = -5.0
X_RIGHT = 5.0


def find_contact_position(x: np.ndarray, rho: np.ndarray,
                          rho_mid: float) -> float:
    """Contact position = x where rho = rho_mid (linear interpolation)."""
    d = np.gradient(rho, x)
    i = int(np.argmax(np.abs(d)))
    lo, hi = max(0, i - 4), min(len(x), i + 5)
    sx, sr = x[lo:hi], rho[lo:hi]
    sign = np.sign(sr - rho_mid)
    idx = np.where(np.diff(sign) != 0)[0]
    if len(idx) == 0:
        # fallback: steepest-gradient location
        return float(x[i])
    k = int(idx[0])
    f = (rho_mid - sr[k]) / (sr[k + 1] - sr[k])
    return float(sx[k] + f * (sx[k + 1] - sx[k]))


def run_benchmark(T: float = T_END, res: int = 100, h_factor: float = 2.5) -> dict:
    cfg = SodSPHConfig(
        n_particles=res,
        x_left=X_LEFT,
        x_right=X_RIGHT,
        x_diaphragm=X_CONTACT_0,
        gamma=GAMMA,
        rho_L=RHO_L,
        p_L=P0,
        u_L=U0,
        rho_R=RHO_R,
        p_R=P0,
        u_R=U0,
        t_end=T,
        h_factor=h_factor,
        init_smoothing=1.5,
        alpha_av=1.0,
        beta_av=2.0,
        eta2=0.01,
        alpha_u=0.0,
        cfl=0.15,
        pressure_form="arithmetic",
        max_steps=400000,
        # Galilean-invariant walls: move with the bulk velocity so the ghost
        # particles carry zero relative velocity -> zero artificial force.
        v_wall_L=U0,
        v_wall_R=U0,
    )

    dx = cfg.dx
    rho_mid = 0.5 * (RHO_L + RHO_R)
    print(f"SPH-1D-CONTACT-DISCONTINUITY  (T={T}, res={res}, h_factor={h_factor})")
    print(f"  domain=[{X_LEFT},{X_RIGHT}]  dx={dx:.6g}  h={cfg.h:.6g}")
    print(f"  left : rho={RHO_L} p={P0} u={U0}")
    print(f"  right: rho={RHO_R} p={P0} u={U0}")
    print(f"  walls: v_wall_L=v_wall_R={U0} (Galilean-invariant)")

    result = run_sod_sph(cfg, output_times=[T])
    snap = result["snapshots"][-1]
    x, rho = snap["x"], snap["rho"]

    x_contact_sph = find_contact_position(x, rho, rho_mid)

    # Reference: exact Riemann contact position at t=T.
    x_contact_ref = X_CONTACT_0 + U0 * T
    contact_speed_ref = U0
    contact_speed_sph = (x_contact_sph - X_CONTACT_0) / T

    rel_err_pos = abs(x_contact_sph - x_contact_ref) / abs(x_contact_ref)
    rel_err_spd = abs(contact_speed_sph - contact_speed_ref) / abs(contact_speed_ref)
    verdict = "PASS" if (rel_err_pos <= REL_TOL and rel_err_spd <= REL_TOL) else "FAIL"

    print(f"\n  contact_speed            ref={contact_speed_ref:.6g}  "
          f"got={contact_speed_sph:.6g}  rel_err={rel_err_spd:.3e}")
    print(f"  contact_position_at_t_T  ref={x_contact_ref:.6g}  "
          f"got={x_contact_sph:.6g}  rel_err={rel_err_pos:.3e}")
    print(f"  tolerance rel_tol={REL_TOL}  ->  {verdict}")

    results = {
        "T": T,
        "res": res,
        "h_factor": h_factor,
        "domain": [X_LEFT, X_RIGHT],
        "dx": dx,
        "h": cfg.h,
        "x_contact_ref": x_contact_ref,
        "x_contact_sph": x_contact_sph,
        "contact_speed_ref": contact_speed_ref,
        "contact_speed_sph": contact_speed_sph,
        "rel_error": {
            "contact_position_at_t_T": rel_err_pos,
            "contact_speed": rel_err_spd,
        },
        "tolerance": {"rel_tol": REL_TOL, "quantity": "contact_position_at_t_T"},
        "verdict": verdict,
        "steps": result["steps"],
        "t_final": result["t_final"],
        "energy_rel_change": result["energy_rel_change"],
        "neighbours": result["neighbours"],
        "rho_min": float(rho.min()),
        "rho_max": float(rho.max()),
    }
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n  results -> {out}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run SPH-1D-CONTACT-DISCONTINUITY")
    ap.add_argument("--T", type=float, default=T_END)
    ap.add_argument("--res", type=int, default=100)
    ap.add_argument("--h-factor", type=float, default=2.5)
    a = ap.parse_args()
    run_benchmark(T=a.T, res=a.res, h_factor=a.h_factor)
