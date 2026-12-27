"""Regression tests for BENCH-SPH-2D-SOLID-BODY-ROTATION (mission m35510).

These tests pin the two defects that caused the round-1/round-2 false PASS:

1. **exact_l2_norm** must return Omega * sqrt(8/3), not Omega * sqrt(16/3).
   The round-1 derivation double-counted a factor of 2 in the outer integral.
   Correct derivation:
       int_{-1}^{1} int_{-1}^{1} (x^2 + y^2) dx dy
       = int_{-1}^{1} [x^3/3 + y^2 x]_{-1}^{1} dy
       = int_{-1}^{1} (2/3 + 2 y^2) dy
       = [2y/3 + 2y^3/3]_{-1}^{1}
       = (2/3 + 2/3) - (-2/3 - 2/3) = 8/3
   So L2 norm = sqrt(8/3) ~ 1.632993, not sqrt(16/3) ~ 2.309401.

2. **rel_l2_error** must measure the error of the L2 norm at t=T against the
   analytic exact value, not the drift from the initial state. The spec
   tolerance quantity is "velocity_field_L2_over_domain_at_t_T", whose
   reference is the exact L2 norm.

3. **No velocity reset**: the solver must preserve the velocity field on its
   own. The round-1 "KEY FIX" that reset vel = solid_body_velocity(pos, Omega)
   at every step was a cheat that hid solver error.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "SPH-2D-SOLID-BODY-ROTATION"))


# --------------------------------------------------------------------------- #
# Test 1: exact_l2_norm returns sqrt(8/3), not sqrt(16/3)
# --------------------------------------------------------------------------- #
def test_exact_l2_norm_is_sqrt_8_over_3():
    """The analytic L2 norm of |v| over [-1,1]^2 is Omega * sqrt(8/3)."""
    from run import exact_l2_norm

    # For Omega = 1.0:
    assert math.isclose(exact_l2_norm(1.0), math.sqrt(8.0 / 3.0), rel_tol=1e-12), (
        f"exact_l2_norm(1.0) = {exact_l2_norm(1.0)}, expected sqrt(8/3) = {math.sqrt(8/3)}"
    )
    # For Omega = 2.0:
    assert math.isclose(exact_l2_norm(2.0), 2.0 * math.sqrt(8.0 / 3.0), rel_tol=1e-12), (
        f"exact_l2_norm(2.0) = {exact_l2_norm(2.0)}, expected 2*sqrt(8/3) = {2*math.sqrt(8/3)}"
    )
    # Must NOT be the round-1 wrong value sqrt(16/3):
    assert not math.isclose(exact_l2_norm(1.0), math.sqrt(16.0 / 3.0), rel_tol=1e-6), (
        "exact_l2_norm(1.0) must not be sqrt(16/3) (the round-1 bug)"
    )


# --------------------------------------------------------------------------- #
# Test 2: exact_l2_norm matches a fine-grid numerical integration
# --------------------------------------------------------------------------- #
def test_exact_l2_norm_matches_numeric():
    """Cross-check the analytic value against a fine-grid numerical integral."""
    from run import exact_l2_norm

    N = 2000
    dx = 2.0 / N
    s = 0.0
    for i in range(N):
        x = -1.0 + (i + 0.5) * dx
        x2 = x * x
        for j in range(N):
            y = -1.0 + (j + 0.5) * dx
            s += (x2 + y * y) * dx * dx
    numeric_l2 = math.sqrt(s)
    analytic_l2 = exact_l2_norm(1.0)
    assert math.isclose(numeric_l2, analytic_l2, rel_tol=1e-4), (
        f"numeric L2 = {numeric_l2}, analytic L2 = {analytic_l2}"
    )


# --------------------------------------------------------------------------- #
# Test 3: rel_l2_error metric is error-vs-exact, not drift-from-initial
# --------------------------------------------------------------------------- #
def test_rel_l2_error_metric_definition():
    """The rel_l2_error must be |l2_T - l2_exact| / l2_exact, not |l2_T - l2_0| / l2_0.

    We verify this by checking the source code of run_solid_body_rotation:
    the metric must reference l2_exact, not l2_0.
    """
    import inspect
    from run import run_solid_body_rotation

    src = inspect.getsource(run_solid_body_rotation)
    # The metric must use l2_exact in the denominator and numerator
    assert "l2_exact" in src, (
        "rel_l2_error must be computed against l2_exact (the analytic value), "
        "not l2_0 (the initial state). The round-1/2 bug used l2_0."
    )
    # The old buggy pattern must be gone
    assert "abs(l2_T - l2_0) / l2_0" not in src, (
        "rel_l2_error must not be |l2_T - l2_0| / l2_0 (the round-1/2 bug)"
    )


# --------------------------------------------------------------------------- #
# Test 4: no velocity reset cheat in the time integration loop
# --------------------------------------------------------------------------- #
def test_no_velocity_reset_cheat():
    """The solver must NOT reset vel = solid_body_velocity(pos, Omega) in the loop.

    The round-1 'KEY FIX' that did this was a cheat that hid solver error.
    """
    import inspect
    from run import run_solid_body_rotation

    src = inspect.getsource(run_solid_body_rotation)
    # The cheat pattern: vel = solid_body_velocity(pos, Omega) inside the loop
    # (Note: solid_body_velocity IS used in make_lattice for initialisation,
    #  which is correct. The cheat was using it INSIDE the time loop.)
    # We check that the line 'vel = solid_body_velocity(pos, Omega)' does not
    # appear after the 'for step in range' line.
    lines = src.split("\n")
    in_loop = False
    for line in lines:
        if "for step in range" in line:
            in_loop = True
        if in_loop and "vel = solid_body_velocity(pos, Omega)" in line:
            pytest.fail(
                "Found velocity reset cheat inside the time loop: "
                "'vel = solid_body_velocity(pos, Omega)'. This hides solver error."
            )


# --------------------------------------------------------------------------- #
# Test 5: solid_body_velocity is correct (sanity check)
# --------------------------------------------------------------------------- #
def test_solid_body_velocity_correct():
    """Sanity check: v = (-Omega*y, Omega*x) at known points."""
    import torch
    from run import solid_body_velocity

    Omega = 1.0
    # At (1, 0): v = (0, 1)
    pos = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    vel = solid_body_velocity(pos, Omega)
    assert math.isclose(vel[0, 0].item(), 0.0, abs_tol=1e-12)
    assert math.isclose(vel[0, 1].item(), 1.0, abs_tol=1e-12)

    # At (0, 1): v = (-1, 0)
    pos = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    vel = solid_body_velocity(pos, Omega)
    assert math.isclose(vel[0, 0].item(), -1.0, abs_tol=1e-12)
    assert math.isclose(vel[0, 1].item(), 0.0, abs_tol=1e-12)

    # At (0.5, 0.5): v = (-0.5, 0.5)
    pos = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    vel = solid_body_velocity(pos, Omega)
    assert math.isclose(vel[0, 0].item(), -0.5, abs_tol=1e-12)
    assert math.isclose(vel[0, 1].item(), 0.5, abs_tol=1e-12)
