"""Regression tests for the two-layer Kelvin-Helmholtz integrator (m31074).

Each test pins one property the case relies on.  The three that are easy to
get silently wrong are:

* ``test_reference_is_growth_rate_not_advection`` -- the benchmark spec
  (m31074) quotes ``omega = 0.166667`` from
  ``omega^2 = (k^2 dU^2/4)(rho1-rho2)^2/(rho1+rho2)^2``, which is the *real
  part* (mean-flow advection) of the dispersion relation, not the growth rate.
  The growth rate (imaginary part) is ``sigma = k sqrt(rho1 rho2) dU/
  (rho1+rho2) = 0.471405``.  This test pins the distinction so a future
  "fix" cannot silently re-point the reference at the advection value.
* ``test_base_velocity_is_x_only`` -- the two layers slide past each other in
  ``x`` (``U1 = +0.5``, ``U2 = -0.5``); the ``y``-component of the base state
  is zero.  A first draft set ``(U1, U1)`` / ``(U2, U2)`` (a diagonal base
  flow), which produced a spurious vertical drive and a 17x-too-fast
  amplitude growth; this test pins the corrected field.
* ``test_periodic_pairs_2d_folds_all_images`` -- the ``4N``-particle
  ``cell_linked_pairs`` cloud must fold every image partner back with
  ``mod N`` (a ``j - n`` fold leaves the ``y``- and ``xy``-image indices
  ``>= N`` and crashes the RHS with an out-of-bounds index).
"""
from __future__ import annotations

import math

import pytest
import torch

from tensorsph.kelvin_helmholtz import (
    KHConfig,
    build_box,
    periodic_pairs_2d,
    number_density_2d,
    kh_rhs,
    theory_growth_rate,
    run_case,
)


def small_cfg(**kw) -> KHConfig:
    base = dict(n=16, t_end=0.0)
    base.update(kw)
    return KHConfig(**base)


# --------------------------------------------------------------------------- #
# Reference values
# --------------------------------------------------------------------------- #

def test_reference_is_growth_rate_not_advection():
    """The KH reference is the growth rate (0.4714), not the advection (0.1667).

    The spec's formula ``(k dU/2 (rho1-rho2)/(rho1+rho2))^2`` is the *real
    part* of the dispersion relation squared; the growth rate is
    ``k sqrt(rho1 rho2) dU/(rho1+rho2)``.  The two differ by the
    ``sqrt(rho1 rho2)`` vs ``(rho1-rho2)/2`` factor: the spec's formula
    vanishes for equal densities (where the vortex-sheet result is ``k dU/2``),
    while the correct one does not.
    """
    cfg = KHConfig()
    ref = theory_growth_rate(cfg)
    assert abs(ref["sigma"] - 0.4714045207910317) < 1e-12
    assert abs(ref["omega_r"] - 0.16666666666666666) < 1e-12
    # the spec's formula is the advection real part, not the growth rate
    assert abs(ref["spec_omega"] - ref["omega_r"]) < 1e-12
    assert ref["sigma"] > ref["omega_r"]
    # equal densities: the spec's formula vanishes, the growth rate does not
    cfg_eq = KHConfig(rho1=1000.0, rho2=1000.0)
    ref_eq = theory_growth_rate(cfg_eq)
    assert abs(ref_eq["spec_omega"]) < 1e-12
    assert abs(ref_eq["sigma"] - 0.5) < 1e-12  # k dU / 2 (vortex sheet)


# --------------------------------------------------------------------------- #
# Initial condition
# --------------------------------------------------------------------------- #

def test_base_velocity_is_x_only():
    """The two-layer base state slides in x only (no spurious vertical drive)."""
    cfg = small_cfg()
    state = build_box(cfg, perturb=True)
    vel = state["vel"]
    # x-component: +0.5 in the upper layer, -0.5 in the lower
    assert torch.allclose(vel[state["is_upper"], 0],
                          torch.full_like(vel[state["is_upper"], 0], cfg.U1))
    assert torch.allclose(vel[~state["is_upper"], 0],
                          torch.full_like(vel[~state["is_upper"], 0], cfg.U2))
    # y-component: only the (small) linear-mode kick, not the base velocity
    assert vel[:, 1].abs().max() < 0.01 * cfg.dU


def test_two_layer_box_has_correct_phases():
    """Half the particles are upper (rho1), half lower (rho2), at y = pi."""
    cfg = small_cfg()
    state = build_box(cfg, perturb=False)
    n = cfg.n * cfg.n
    assert state["pos"].shape[0] == n
    assert state["is_upper"].sum().item() == n // 2
    assert torch.allclose(state["rho0"][state["is_upper"]],
                          torch.full_like(state["rho0"][state["is_upper"]],
                                          cfg.rho1))
    assert torch.allclose(state["rho0"][~state["is_upper"]],
                          torch.full_like(state["rho0"][~state["is_upper"]],
                                          cfg.rho2))


# --------------------------------------------------------------------------- #
# Periodic pair search
# --------------------------------------------------------------------------- #

def test_periodic_pairs_2d_folds_all_images():
    """Every image partner (x, y, xy) folds back with ``mod N`` (no OOB)."""
    cfg = small_cfg()
    state = build_box(cfg, perturb=True)
    pos = state["pos"]
    pairs = periodic_pairs_2d(pos, 2.0 * cfg.h, cfg.Lx, cfg.Ly)
    assert pairs.numel() > 0
    i, j = pairs.unbind(dim=1)
    assert i.max() < pos.shape[0]
    assert j.max() < pos.shape[0]
    # every pair is within the minimum-image cutoff
    sep = pos[i] - pos[j]
    sep[:, 0] = sep[:, 0] - cfg.Lx * torch.round(sep[:, 0] / cfg.Lx)
    sep[:, 1] = sep[:, 1] - cfg.Ly * torch.round(sep[:, 1] / cfg.Ly)
    assert (sep.norm(dim=1) <= 2.0 * cfg.h + 1e-9).all()


def test_number_density_matches_lattice_sum():
    """On a complete lattice the kernel sum equals ``lattice_kernel_sum``."""
    from tensorsph.droplet_impact import lattice_kernel_sum
    cfg = small_cfg()
    state = build_box(cfg, perturb=False)
    pos = state["pos"]
    pairs = periodic_pairs_2d(pos, 2.0 * cfg.h, cfg.Lx, cfg.Ly)
    delta = number_density_2d(pos, pairs, cfg.h, cfg.Lx, cfg.Ly)
    delta0 = lattice_ker_sum = lattice_kernel_sum(cfg.h, cfg.dx)
    # the periodic box has no walls, so every particle has full support
    assert abs(delta.mean() - delta0) / delta0 < 1e-3


# --------------------------------------------------------------------------- #
# RHS / equilibrium
# --------------------------------------------------------------------------- #

def test_base_state_has_zero_acceleration():
    """The unperturbed two-layer box is in equilibrium (p = 0, a = 0)."""
    cfg = small_cfg()
    state = build_box(cfg, perturb=False)
    pos, mass, rho0 = state["pos"], state["mass"], state["rho0"]
    vel = state["vel"]
    pairs = periodic_pairs_2d(pos, 2.0 * cfg.h, cfg.Lx, cfg.Ly)
    ref = (number_density_2d(pos, pairs, cfg.h, cfg.Lx, cfg.Ly),
           torch.ones(pos.shape[0], dtype=pos.dtype))
    rho, p, acc, ratio = kh_rhs(pos, vel, mass, rho0, cfg, pairs, ref)
    assert p.abs().max() < 1e-6
    assert acc.abs().max() < 1e-6


# --------------------------------------------------------------------------- #
# Growth (smoke)
# --------------------------------------------------------------------------- #

def test_early_growth_is_positive_and_bounded():
    """The interface amplitude grows (positive rate) and stays bounded.

    A short run (N=16, t_end=0.8) must show a positive early growth rate
    (the KH mode is unstable) with a finite amplitude -- a regression that
    catches a sign error in the pressure force or a blow-up in the RHS.
    """
    cfg = KHConfig(n=16, t_end=0.8, fit_lo=0.3, fit_hi=0.7)
    res = run_case(cfg, snapshot=False)
    fit = res["fit"]
    assert fit["n_fit"] >= 6
    assert fit["sigma"] > 0.0
    assert math.isfinite(res["max_amplitude"])
    assert res["max_amplitude"] < 1.0  # no blow-up
