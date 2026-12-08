"""Regression test: B2 dam-break total-mechanical-energy conservation.

Root cause (m30924): the dam-break case defaulted to the *hydrostatic*
initialization (``hydrostatic_init=True``), which compresses the column at the
floor so that the Tait-EOS pressure profile ``p = rho0 g (H-y)`` is in
discrete equilibrium with gravity.  That compressed column stores internal
energy

    E_int(0) = sum_i m_i p_i / ((gamma-1) rho_i) = E0 / (gamma-1) ~= 0.167 E0

which is released as mechanical energy during the break, pushing
``E_k + E_p`` up to ``1.079 E0`` and tripping the ``E/E0 <= 1.05`` gate even
though the *total* energy ``E_k + E_p + E_int`` is conserved.  The gate is
defined for the incompressible limit (``E_int = 0``), so the case must start
from a uniform-density state (``hydrostatic_init=False``, ``p = 0``) to
isolate mechanical-energy conservation.

This test pins the fix: a short B2 dam-break run started from the
uniform-density state must keep ``max_t E(t)/E(0) <= 1.05`` and
``E(t_end)/E(0) > 0.7``.  With the pre-fix hydrostatic initialization the
same run reaches ``~1.06 E0`` by ``t = 0.6 s`` and fails the upper gate.
"""
from __future__ import annotations

import math

import pytest

from tensorsph.dam_break import DamBreakConfig, run_case


def _energy_series(cfg):
    """Run the case and return (times, E_over_E0) with E0 = 2 rho g a^3."""
    run = run_case(cfg)
    a = cfg.column_width
    E0 = 2.0 * cfg.rho0 * cfg.gravity * a ** 3
    return run.times, [
        (ke + pe) / E0 for ke, pe in zip(run.kinetic_energy, run.potential_energy)
    ]


def _make_cfg(hydrostatic_init: bool) -> DamBreakConfig:
    a = 0.2
    cfg = DamBreakConfig(
        dx=2.0 * a / 16.0,          # H/dx = 16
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
        hydrostatic_init=hydrostatic_init,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(0.6 / cfg.dt))
    cfg.output_every = max(1, int(round(0.002 / cfg.dt)))
    return cfg


def test_uniform_init_conserves_mechanical_energy():
    """Post-fix: uniform-density start keeps E/E0 within the conservation gate."""
    cfg = _make_cfg(hydrostatic_init=False)
    times, ratio = _energy_series(cfg)
    max_ratio = max(ratio)
    end_ratio = ratio[-1]
    # Upper gate: no spurious growth.
    assert max_ratio <= 1.05, (
        f"spurious energy growth: max E/E0 = {max_ratio:.4f} > 1.05 at "
        f"t = {times[ratio.index(max_ratio)]:.3f} s")
    # Lower gate: bounded physical loss.
    assert end_ratio > 0.7, (
        f"excessive energy loss: E(t_end)/E0 = {end_ratio:.4f} <= 0.7")


def test_hydrostatic_init_releases_internal_energy():
    """Pre-fix behaviour pinned: the hydrostatic start stores E_int(0) = E0/(gamma-1)
    and releases it as mechanical energy, tripping the upper gate by t = 0.6 s.

    This documents *why* the case must start from the uniform-density state:
    the rise is a physical internal->mechanical exchange (total energy is
    conserved), not a numerical leak, but it exceeds the incompressible-limit
    gate the benchmark is defined against.
    """
    cfg = _make_cfg(hydrostatic_init=True)
    times, ratio = _energy_series(cfg)
    max_ratio = max(ratio)
    # The hydrostatic column stores E0/(gamma-1) = E0/6 of internal energy;
    # by t = 0.6 s a substantial fraction has been released, pushing the
    # mechanical energy above the 1.05 gate.
    assert max_ratio > 1.05, (
        f"expected the hydrostatic start to exceed the gate (max E/E0 = "
        f"{max_ratio:.4f}); if this flips, the initialization or the EOS has "
        f"changed and the energy budget must be re-derived")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
