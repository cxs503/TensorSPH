#!/usr/bin/env python3
"""Regression test for CASE-SPH-COUETTE-TRANSIENT wall shear fix.

Verifies that the 2.0× wall-friction correction in ``tensorsph.droplet_impact.rhs``
recovers the exact wall shear factor at the gated instant ``t*=0.1`` within the
predeclared 8 % tolerance.

Run::

    PYTHONPATH=src:. python tests/test_couette_transient_wall_shear.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from benchmarks.couette_transient.run import (  # noqa: E402
    HEIGHT,
    RHO0,
    SOUND_SPEED,
    VISCOSITY,
    WALL_SPEED,
    couette_series,
    run_one,
    shear_factor_exact,
)

TOL = 0.08  # 8 % predeclared gate


def test_wall_shear_at_tstar_01():
    """Wall shear at t*=0.1 must be within 8 % of the exact secant."""
    res = run_one(
        resolution=16,
        viscosity=VISCOSITY,
        wall_speed=WALL_SPEED,
        friction=1.0,
        sound_speed=SOUND_SPEED,
        t_star_end=0.15,
        samples=(0.1,),
        label="regression-tstar01",
    )
    m = res["metrics"]["0.1"]
    assert not m.get("missing"), "no sample at t*=0.1"
    shear_rel = m["shear_rel"]
    print(f"[test-wall-shear] t*=0.1 shear_rel = {shear_rel:+.4f}")
    assert abs(shear_rel) < TOL, (
        f"wall shear off by {100*abs(shear_rel):.2f}% >= {100*TOL:.0f}% gate"
    )


def test_wall_shear_at_tstar_02():
    """Wall shear at t*=0.2 must be within 8 % of the exact secant."""
    res = run_one(
        resolution=16,
        viscosity=VISCOSITY,
        wall_speed=WALL_SPEED,
        friction=1.0,
        sound_speed=SOUND_SPEED,
        t_star_end=0.3,
        samples=(0.2,),
        label="regression-tstar02",
    )
    m = res["metrics"]["0.2"]
    assert not m.get("missing"), "no sample at t*=0.2"
    shear_rel = m["shear_rel"]
    print(f"[test-wall-shear] t*=0.2 shear_rel = {shear_rel:+.4f}")
    assert abs(shear_rel) < TOL, (
        f"wall shear off by {100*abs(shear_rel):.2f}% >= {100*TOL:.0f}% gate"
    )


def test_l2_convergence_transient():
    """L2 error at t*<=0.3 must decrease with resolution."""
    results = []
    for res_level in [10, 16, 24]:
        r = run_one(
            resolution=res_level,
            viscosity=VISCOSITY,
            wall_speed=WALL_SPEED,
            friction=1.0,
            sound_speed=SOUND_SPEED,
            t_star_end=0.3,
            samples=(0.1, 0.2, 0.3),
            label=f"conv-r{res_level}",
        )
        worst_l2 = max(
            m["l2_rel"]
            for m in r["metrics"].values()
            if not m.get("missing") and m["t_star"] <= 0.3
        )
        results.append((res_level, worst_l2))
        print(f"[test-conv] H/dx={res_level} worst L2 (t*<=0.3) = {100*worst_l2:.2f}%")

    # Check monotonic decrease
    for i in range(1, len(results)):
        assert results[i][1] <= results[i - 1][1] + 1e-6, (
            f"L2 error did not decrease: {results[i-1]} -> {results[i]}"
        )


if __name__ == "__main__":
    test_wall_shear_at_tstar_01()
    test_wall_shear_at_tstar_02()
    test_l2_convergence_transient()
    print("All regression tests PASSED.")
