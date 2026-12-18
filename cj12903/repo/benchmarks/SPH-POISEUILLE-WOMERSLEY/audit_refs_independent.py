#!/usr/bin/env python3
"""m30059 independent reference audit for SPH-POISEUILLE-WOMERSLEY.

Deliberately does NOT import tensorsph.  The six reference quantities of
benchmarks/SPH-POISEUILLE-WOMERSLEY/case.json are re-derived here by
independent methods:

* R1 steady centreline u_max: closed form g0 H^2 / (8 nu) (White 3rd ed.
  Sec. 3-2.2; Batchelor Sec. 4.2) -- hand algebra, no library.
* R2 Womersley centreline amplitude/phase at omega = 13.0 (Wo = 1.8) and
  31.4 (Wo = 2.8): the periodic state solves
      i*omega*U = nu*U'' + g0,  U(0) = U(H) = 0
  which is integrated here with scipy.integrate.solve_bvp (a finite-
  difference BVP solver, methodologically independent of the cosh closed
  form in src/tensorsph/womersley.py).  A second independent derivation
  solves the same BVP symbolically with sympy (general solution + manual
  boundary-condition elimination).
* R3 combined Couette-Poiseuille backflow minimum:
      u(y) = g*y*(H-y)/(2 nu) + U_w*y/H,  g = -4.905, U_w = +1.47
  u_min at y* = H/2 + nu*U_w/(g*H) (elementary calculus).

Output: audit_refs_independent.json with every value at full precision.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ---- case parameters (from case.json, SI) ----
H = 0.1
NU = 0.01
G0 = 9.81
OMEGA = 13.0
OMEGA_FAST = 31.4
G3 = -4.905
UW = 1.47


def r1_steady_umax() -> float:
    """u_max = g0 H^2 / (8 nu) at y = H/2 of u = g0 (H-y) y / (2 nu)."""
    return G0 * H * H / (8.0 * NU)


def r2_bvp(omega: float) -> tuple[float, float]:
    """|U(H/2)| and arg U(H/2) from a finite-difference discretisation.

    nu U'' - i w U = -g0 on (0, H), U(0) = U(H) = 0, central differences on
    N+2 nodes (N interior), tridiagonal complex system solved with numpy.
    Methodologically independent of the cosh closed form.
    """
    N = 4000  # interior nodes; H/2 is a grid node (N even)
    h = H / (N + 1)
    # nu U'' - i w U = -g0  ->  (2 nu/h^2 + i w) U_j - (nu/h^2)(U_{j+1}+U_{j-1}) = g0
    main = 2.0 * NU / h**2 + 1j * omega
    off = -NU / h**2
    A = np.diag(main * np.ones(N)) + np.diag(off * np.ones(N - 1), 1) \
        + np.diag(off * np.ones(N - 1), -1)
    rhs = G0 * np.ones(N)
    U = np.linalg.solve(A, rhs)
    uc = U[N // 2]  # y = H/2
    return float(abs(uc)), float(np.angle(uc))


def r2_sympy(omega: float) -> tuple[float, float]:
    """Independent symbolic solve of the same BVP with sympy.

    General solution of nu U'' - i w U = -g0, then the two boundary
    conditions U(0) = U(H) = 0 are applied by hand (linear system in the
    two integration constants).
    """
    import sympy as sp

    y, Hs, nus, g0s, oms = sp.symbols("y H nu g0 omega", positive=True)
    C1, C2 = sp.symbols("C1 C2")
    U = sp.Function("U")
    ode = sp.Eq(nus * U(y).diff(y, 2) - sp.I * oms * U(y), -g0s)
    gen = sp.dsolve(ode).rhs
    # eliminate the two constants from U(0) = 0 and U(H) = 0
    eqs = [sp.Eq(gen.subs(y, 0), 0), sp.Eq(gen.subs(y, Hs), 0)]
    consts = sp.solve(eqs, [C1, C2], dict=True)[0]
    expr = sp.simplify(gen.subs(consts))
    val = complex(sp.N(expr.subs({Hs: H, nus: NU, g0s: G0, oms: omega,
                                  y: H / 2.0}), 30))
    return float(abs(val)), float(np.angle(val))


def r3_backflow() -> tuple[float, float]:
    """u_min of u(y) = g y (H-y)/(2 nu) + U_w y/H and its location y*."""
    # du/dy = g (H - 2y)/(2 nu) + U_w/H = 0  ->  y* = H/2 + nu U_w/(g H)
    ystar = H / 2.0 + NU * UW / (G3 * H)
    u = G3 * ystar * (H - ystar) / (2.0 * NU) + UW * ystar / H
    return float(u), float(ystar)


def main() -> int:
    out: dict = {"params": {"H": H, "nu": NU, "g0": G0, "omega": OMEGA,
                            "omega_fast": OMEGA_FAST, "R3_g": G3,
                            "R3_U_w": UW}}
    out["R1_steady_centreline_u_max"] = r1_steady_umax()

    amp13, pha13 = r2_bvp(OMEGA)
    out["R2_centreline_amplitude_at_Wo_1.8_bvp"] = amp13
    out["R2_centreline_phase_at_Wo_1.8_bvp"] = pha13
    amp13s, pha13s = r2_sympy(OMEGA)
    out["R2_centreline_amplitude_at_Wo_1.8_sympy"] = amp13s
    out["R2_centreline_phase_at_Wo_1.8_sympy"] = pha13s

    amp31, pha31 = r2_bvp(OMEGA_FAST)
    out["R2_centreline_amplitude_at_Wo_2.8_bvp"] = amp31
    out["R2_centreline_phase_at_Wo_2.8_bvp"] = pha31
    amp31s, pha31s = r2_sympy(OMEGA_FAST)
    out["R2_centreline_amplitude_at_Wo_2.8_sympy"] = amp31s
    out["R2_centreline_phase_at_Wo_2.8_sympy"] = pha31s

    umin, ystar = r3_backflow()
    out["R3_backflow_minimum_velocity_u_min"] = umin
    out["R3_backflow_location_y_star"] = ystar

    # cross-method agreement (bvp vs sympy)
    out["cross_method_rel_diff"] = {
        "amp_13": abs(amp13 - amp13s) / amp13s,
        "pha_13": abs(pha13 - pha13s),
        "amp_31": abs(amp31 - amp31s) / amp31s,
        "pha_31": abs(pha31 - pha31s),
    }

    (HERE / "audit_refs_independent.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
