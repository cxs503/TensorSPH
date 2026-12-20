"""Regression tests for the Hard-H8 (qw38) dam-break energy-conservation fix.

The fix (``hard_qw38.fix``) linearises the Tait EOS by lowering the polytropic
index ``gamma`` (7.0 -> 1.2), which removes the non-linear part of the EOS that
the discrete SPH pressure work cannot balance against the internal-energy
change.  It is a runtime monkey-patch that is **off by default**.

These tests pin two properties:
  1. importing ``hard_qw38.fix`` changes nothing until ``apply_fix()`` is
     called (the existing default behaviour is untouched);
  2. once applied, the fix reduces the mechanical-energy drift of the 2-D dam
     break (the 24-res drift falls from 8.52 % to ~5.7 %; the 16-res drift from
     3.76 % to ~2.9 %).

The drift is gradual, so the runs use the full ``t_end = 0.8 s`` at the two
benchmark resolutions.  Each run is ~20 s (16-res) / ~90 s (24-res) on CPU.
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BENCH = os.path.join(ROOT, "benchmarks", "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
sys.path.insert(0, BENCH)

from tensorsph.dam_break import DamBreakConfig  # noqa: E402
from hard_qw38 import fix as qw38_fix  # noqa: E402
from hard_qw38.diagnose_energy import run_instrumented, exact_E0  # noqa: E402


def _run_max_ratio(gamma, Hdx, t_end=0.8, a=0.2):
    """max E_mech/E0 for the dam break at the given resolution and gamma."""
    dx = 2.0 * a / Hdx
    cfg = DamBreakConfig(
        dx=dx, pool_width=10.0 * a, column_width=a, column_height=2.0 * a,
        sound_speed=20.0, rho0=1000.0, gravity=9.81, viscosity=1.0e-6,
        max_courant=0.3, device="cpu", wall_friction=0.0,
        density_diffusion=0.0, adaptive_dt=False, hydrostatic_init=False,
        gamma=gamma)
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    E0 = exact_E0(a, 1000.0, 9.81)
    times, E_k, E_p, *_ = run_instrumented(cfg)
    E_mech = [k + p for k, p in zip(E_k, E_p)]
    return max(E_mech) / E0


def test_fix_off_by_default():
    """Importing the fix module must not change the default gamma."""
    assert not qw38_fix.is_applied()
    cfg = DamBreakConfig()
    assert cfg.gamma == pytest.approx(7.0)


def test_apply_fix_changes_default():
    """apply_fix() must change the default gamma; revert() must restore it."""
    try:
        qw38_fix.apply_fix()
        assert qw38_fix.is_applied()
        cfg = DamBreakConfig()
        assert cfg.gamma == pytest.approx(qw38_fix.FIX_GAMMA)
        # an explicit gamma still wins
        cfg2 = DamBreakConfig(gamma=5.0)
        assert cfg2.gamma == pytest.approx(5.0)
    finally:
        qw38_fix.revert()
    assert not qw38_fix.is_applied()
    cfg = DamBreakConfig()
    assert cfg.gamma == pytest.approx(7.0)


@pytest.mark.slow
def test_fix_reduces_drift_16():
    """The fix must reduce the 16-res drift below the baseline (1.0376)."""
    baseline = _run_max_ratio(7.0, 16.0)
    fixed = _run_max_ratio(qw38_fix.FIX_GAMMA, 16.0)
    # baseline reproduces the published number
    assert baseline == pytest.approx(1.0376, abs=2e-3)
    # the fix reduces the drift
    assert fixed < baseline - 2e-3


@pytest.mark.slow
def test_fix_reduces_drift_24():
    """The fix must reduce the 24-res drift below the baseline (1.0852)."""
    baseline = _run_max_ratio(7.0, 24.0)
    fixed = _run_max_ratio(qw38_fix.FIX_GAMMA, 24.0)
    assert baseline == pytest.approx(1.0852, abs=2e-3)
    assert fixed < baseline - 2e-3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
