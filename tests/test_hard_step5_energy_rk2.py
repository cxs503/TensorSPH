"""Regression tests for the isolated Hard-H8 energy-stable dam-break fix."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

HARD_STEP5 = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK"
    / "hard_step5"
)
if str(HARD_STEP5) not in sys.path:
    sys.path.insert(0, str(HARD_STEP5))

import tensorsph.dam_break as dam_break
from energy_fix import artificial_viscosity
from fixed_run import run_case_fixed
from tensorsph.dam_break import DamBreakConfig, run_case


def _cfg(hdx: float, t_end: float, output_dt: float = 0.001) -> DamBreakConfig:
    a = 0.2
    dx = 2.0 * a / hdx
    cfg = DamBreakConfig(
        dx=dx,
        pool_width=10.0 * a,
        column_width=a,
        column_height=2.0 * a,
        sound_speed=20.0,
        rho0=1000.0,
        gravity=9.81,
        viscosity=1.0e-6,
        max_courant=0.3,
        device="cpu",
        wall_friction=0.0,
        density_diffusion=0.0,
        adaptive_dt=False,
        hydrostatic_init=False,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(output_dt / cfg.dt)))
    return cfg


def _ratios(run, cfg: DamBreakConfig) -> list[float]:
    e0 = 2.0 * cfg.rho0 * cfg.gravity * cfg.column_width**3
    return [
        (ke + pe) / e0
        for ke, pe in zip(run.kinetic_energy, run.potential_energy)
    ]


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


def test_exact_reference_and_discrete_initial_energy() -> None:
    cfg = _cfg(16.0, 0.0)
    run = run_case_fixed(cfg, av_alpha=0.003)
    e0_exact = 2.0 * cfg.rho0 * cfg.gravity * cfg.column_width**3
    assert e0_exact == pytest.approx(156.96, rel=0.0, abs=1.0e-12)
    assert run.kinetic_energy[0] == 0.0
    assert run.potential_energy[0] / e0_exact == pytest.approx(1.0000533, rel=2.0e-6)


@pytest.mark.parametrize("hdx", [16.0, 24.0])
def test_fixed_run_meets_energy_gate(hdx: float) -> None:
    cfg = _cfg(hdx, 0.8)
    run = run_case_fixed(cfg, av_alpha=0.003)
    ratio = _ratios(run, cfg)
    assert max(ratio) <= 1.05
    assert ratio[-1] > 0.7
    assert run.mass_drift == 0.0
    assert run.escaped == 0
    assert math.isfinite(run.max_speed)


def test_fixed_run_preserves_front_within_predeclared_tolerance() -> None:
    cfg = _cfg(24.0, 0.4)
    baseline = run_case(cfg)
    fixed = run_case_fixed(cfg, av_alpha=0.003)
    assert len(baseline.front) == len(fixed.front)
    max_diff = max(abs(a - b) for a, b in zip(baseline.front, fixed.front))
    assert max_diff <= 0.03


def test_artificial_viscosity_patch_is_opt_in_and_restored() -> None:
    original = dam_break.rhs
    with artificial_viscosity(0.003):
        assert dam_break.rhs is not original
    assert dam_break.rhs is original
