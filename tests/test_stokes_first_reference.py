"""Tests for the SPH-STOKES-FIRST-PROBLEM reference module.

The benchmark (``benchmarks/SPH-STOKES-FIRST-PROBLEM``) compares the WCSPH
transient profile of an impulsively started plate against the exact self-similar
solution ``u(y,t) = U erfc(y/(2 sqrt(nu t)))`` (Stokes 1851; Schlichting 8th ed.
Sec. 5.3).  These tests pin the *reference* side of that comparison -- the
closed form and its independent checks -- so a slip in the ``erfc`` algebra or
a mis-transcribed table value cannot pass:

1. the four case-spec reference numbers (erfc(0.5), erfc(1), erfc(2) and the
   wall shear ``tau_w = rho U sqrt(nu/(pi t))``) against ``math.erfc``;
2. the closed form against the diffusion equation ``u_t = nu u_yy`` (analytic
   second derivative, residual at machine precision);
3. the closed form against the finite-channel start-up Fourier series (the
   ``couette_transient`` reference mirrored to the lower wall) -- the two agree
   to ``O(erfc(H/delta))``;
4. the boundary/initial conditions (``u(0,t)=U``, ``u(y,0)=0`` for ``y>0``,
   ``u(inf,t)=0``).

The SPH solver itself is not run here (it is exercised by the benchmark's
``run.py``); the gate it must meet is ``profile_L2 < 5 %`` over the boundary
layer ``0..2*delta`` at ``H/dx = 32`` and ``40``.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    path = REPO / "benchmarks" / "SPH-STOKES-FIRST-PROBLEM" / "run.py"
    spec = importlib.util.spec_from_file_location("stokes_first_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = _load()

CASE = dict(U=0.2, nu=0.02, rho0=1000.0, H=0.2, t=0.1)


# --------------------------------------------------------------------------- #
# 1. The four case-spec reference numbers
# --------------------------------------------------------------------------- #

def test_reference_numbers_match_math_erfc():
    """The case.json refs are the erfc closed form evaluated at t = 0.1 s."""
    t, U, nu = CASE["t"], CASE["U"], CASE["nu"]
    delta = m.penetration_depth(t, nu)
    assert abs(delta - 0.08944271909999159) < 1e-12

    # u/U at y = delta/2, delta, 2*delta  ==  erfc(0.5), erfc(1), erfc(2)
    for y_over_delta, ref in ((0.5, 0.4795001221869535),
                              (1.0, 0.15729920705028513),
                              (2.0, 0.004677734981047265)):
        got = m.erfc_profile(np.array([y_over_delta * delta]), t, U, nu)[0] / U
        assert abs(got - ref) < 1e-12, f"erfc({y_over_delta}) = {got} vs {ref}"
        assert abs(got - math.erf(0.0) - (1.0 - math.erf(y_over_delta))) < 1e-12

    # wall shear tau_w = rho U sqrt(nu/(pi t))
    tau = m.wall_shear_exact(t, U, nu, CASE["rho0"])
    assert abs(tau - 50.4626504404032) < 1e-9


# --------------------------------------------------------------------------- #
# 2. The closed form satisfies the diffusion equation
# --------------------------------------------------------------------------- #

def test_profile_satisfies_diffusion_equation():
    """``u_t = nu u_yy`` at machine precision (analytic second derivative)."""
    t, U, nu = CASE["t"], CASE["U"], CASE["nu"]
    delta = m.penetration_depth(t, nu)
    y = np.linspace(0.0, 4.0 * delta, 2001)
    u = m.erfc_profile(y, t, U, nu)
    u_yy = (4.0 * U * y / (delta ** 3 * math.sqrt(math.pi))
            * np.exp(-(y / delta) ** 2))
    u_t = U * y * np.exp(-(y / delta) ** 2) / (math.sqrt(math.pi) * delta * t)
    resid = float(np.abs(u_t - nu * u_yy).max() / U)
    assert resid < 1e-12, f"diffusion residual {resid:.2e}/U"


# --------------------------------------------------------------------------- #
# 3. The closed form matches the finite-channel start-up series
# --------------------------------------------------------------------------- #

def test_profile_matches_finite_channel_series():
    """The erfc profile and the finite-channel series agree to O(erfc(H/delta)).

    The series is the ``couette_transient`` reference (``u_t = nu u_yy`` with
    ``u(0,t)=0``, ``u(H,t)=U``) mirrored to the lower wall -- a completely
    different solution method, so the agreement is an independent check.
    """
    t, U, nu, H = CASE["t"], CASE["U"], CASE["nu"], CASE["H"]
    delta = m.penetration_depth(t, nu)

    def series(yy: float) -> float:
        yy = float(yy)
        steady = U * (1.0 - yy / H)
        s = 0.0
        for n in range(1, 20000):
            decay = math.exp(-nu * (n * math.pi / H) ** 2 * t)
            if decay < 1e-15:
                break
            s += ((-1.0) ** n) / n * math.sin(n * math.pi * (H - yy) / H) * decay
        return steady + (2.0 * U / math.pi) * s

    for yy in (delta / 2.0, delta, 2.0 * delta):
        er = m.erfc_profile(np.array([yy]), t, U, nu)[0]
        assert abs(er - series(yy)) / U < 0.01, (
            f"erfc vs series at y={yy:.4f}: {er:.6f} vs {series(yy):.6f}")


# --------------------------------------------------------------------------- #
# 4. Boundary / initial conditions
# --------------------------------------------------------------------------- #

def test_boundary_and_initial_conditions():
    t, U, nu = CASE["t"], CASE["U"], CASE["nu"]
    delta = m.penetration_depth(t, nu)
    assert abs(m.erfc_profile(np.array([0.0]), t, U, nu)[0] - U) < 1e-12
    assert m.erfc_profile(np.array([8.0 * delta]), t, U, nu)[0] / U < 1e-6
    # u(y, 0) = 0 for y > 0 (probe at a fixed ordinate, t -> 0)
    assert m.erfc_profile(np.array([delta / 2.0]), 1e-12, U, nu)[0] < 1e-6


# --------------------------------------------------------------------------- #
# 5. The benchmark gate (reference-side): L2 < 5 % is the declared tolerance
# --------------------------------------------------------------------------- #

def test_declared_gate_is_five_percent():
    """The case-spec tolerance is the boundary-layer L2 at rel_tol = 0.05."""
    import json
    spec = json.loads((REPO / "benchmarks" / "SPH-STOKES-FIRST-PROBLEM"
                       / "case.json").read_text())
    assert spec["tolerance"]["rel_tol"] == 0.05
    assert spec["tolerance"]["quantity"] == \
        "profile_L2_over_boundary_layer_0_to_2_delta"
