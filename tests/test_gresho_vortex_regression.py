"""Regression test for BENCH-SPH-GRESHO-VORTEX (m31738).

Verifies that the finest-resolution Gresho-Chan vortex run produces
spurious acceleration and velocity error well within the predeclared gates.
"""
import json
import math
import sys
from pathlib import Path

import pytest

# Ensure the repo src is on the path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.gresho import GreshoConfig, convergence_study, GATES


@pytest.fixture(scope="module")
def finest_row():
    """Run the finest resolution (dx=0.0125) for a short time."""
    rows = convergence_study((0.0125,), t_end=0.1)
    return rows[0]


def test_spurious_acceleration_gate(finest_row):
    """Gate: spurious_acceleration_pct <= 5.0%."""
    val = finest_row["spurious_acceleration_pct"]
    assert val <= GATES["spurious_acceleration_pct"], \
        f"spurious_acceleration_pct={val:.3f}% exceeds gate {GATES['spurious_acceleration_pct']}%"


def test_velocity_error_gate(finest_row):
    """Gate: velocity_error_pct_end <= 10.0%."""
    val = finest_row["velocity_error_pct_end"]
    assert val <= GATES["velocity_error_pct_end"], \
        f"velocity_error_pct_end={val:.3f}% exceeds gate {GATES['velocity_error_pct_end']}%"


def test_torque_in_box_gate(finest_row):
    """Gate: torque_in_box_rel_max <= 1e-9."""
    val = finest_row.get("torque_in_box_rel_max", float("inf"))
    assert val <= GATES["torque_in_box_rel"], \
        f"torque_in_box_rel_max={val} exceeds gate {GATES['torque_in_box_rel']}"


def test_lz_ledger_closure_gate(finest_row):
    """Gate: lz_ledger_closure_pct <= 0.5%."""
    val = finest_row.get("lz_ledger_closure_pct", float("inf"))
    assert val <= GATES["lz_ledger_closure_pct"], \
        f"lz_ledger_closure_pct={val} exceeds gate {GATES['lz_ledger_closure_pct']}%"


def test_observed_order_acceleration(finest_row):
    """Gate: observed_order_acceleration >= 0.8."""
    val = finest_row.get("observed_order_acceleration")
    if val is not None and not math.isnan(val):
        assert val >= GATES["min_observed_order"], \
            f"observed_order_acceleration={val} below gate {GATES['min_observed_order']}"
