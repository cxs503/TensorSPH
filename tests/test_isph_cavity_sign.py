"""Regression: the closed-box ISPH projection must REDUCE the divergence.

Context
-------
``SPH-LID-CAVITY-RE400`` (m30879) is the Re=400 lid-driven cavity benchmark
vs Ghia, Ghia & Shin (1982).  The first ISPH draft (``tensorsph.isph_cavity``)
solved the pressure Poisson as ``L p = +(rho0/dt) div u*`` while its graph
Laplacian ``L`` approximates ``-grad^2`` (``_lap_coeffs_cavity``, ``coef > 0``).
The sign mismatch makes the projection *double* the discrete divergence every
step instead of removing it -- measured on the 16x16 cavity as
``div_after/div_before ~ 1.05-1.7`` (growing) before the fix, and the velocity
field blows up to ``u_max ~ 1e7`` within ~100 steps.

This test pins the corrected sign: ``L p = -(rho0/dt) div u*``, so the
projection must reduce the divergence of a genuinely divergent test field
(``u_x = sin(2 pi x)``, ``v = 0``) by a measurable factor.  It fails on the
pre-fix code (``div_after > div_before``) and passes on the fixed code
(``div_after < 0.5 * div_before``).
"""
from __future__ import annotations

import math

import torch

from tensorsph.droplet_impact import resolve_device
from tensorsph.isph_cavity import (CavityConfig, build_cavity, pair_geometry,
                                   project, summation_density)


def test_isph_projection_reduces_divergence():
    torch.set_num_threads(4)
    device = resolve_device("cpu")
    cfg = CavityConfig(L=1.0, resolution=16, viscosity=0.0025, U_lid=1.0,
                       t_end=0.1, cfl=0.05)
    cloud = build_cavity(cfg, device)
    n_fluid = cloud["n_fluid"]
    geo = pair_geometry(cloud["pos"], cfg.h)
    rho = summation_density(geo, cloud["mass"], cfg.h)

    # A genuinely divergent test field: u_x = sin(2 pi x), v = 0.
    vel = torch.zeros_like(cloud["pos"])
    x = cloud["pos"][:n_fluid, 0]
    vel[:n_fluid, 0] = torch.sin(2.0 * math.pi * x)
    cloud["vel"] = vel

    out = project(cloud, geo, cfg, 1e-3, rho, n_fluid)
    assert out["div_before"] > 0.0
    # The corrected projection must remove at least half the divergence.
    assert out["div_after"] < 0.5 * out["div_before"], (
        "ISPH projection must reduce the divergence; got "
        "div_after/div_before = %.3f (sign bug: L p = +div instead of -div)"
        % (out["div_after"] / out["div_before"]))
