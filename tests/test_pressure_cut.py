"""The smoothed zero cut-off of the WCSPH pressures: the law and its price.

The Tait law and the Adami wall pressure are cut off at zero.  Hard, the
cut-off is a corner: a particle sitting on it has no pressure derivative, and
a central difference of anything computed from that pressure is wrong for
every particle within the step of the corner.  ``WCSPHConfig.pressure_cut_width``
rounds the corner.  This file pins the law itself; ``test_force_gradients.py``
pins what it does to the gradients of the force map.
"""
from __future__ import annotations

import math

import pytest
import torch

from gradcheck_kit import autograd_of, check_gradient, fd_sweep
from tensorsph.wcsph.solver import WCSPHConfig, pressure_cut, tait_pressure

LN2 = math.log(2.0)
F64 = {"dtype": torch.float64}


def classic_tait(rho: torch.Tensor, cfg: WCSPHConfig) -> torch.Tensor:
    """The law with the hard cut-off: ``max(B[(rho/rho0)^gamma - 1], 0)``."""
    ratio = (rho / cfg.rho0).clamp_min(0.0)
    return (cfg.bulk_modulus * (ratio.pow(cfg.gamma) - 1.0)).clamp_min(0.0)


def densities_at(cfg: WCSPHConfig, *q: float) -> torch.Tensor:
    """Densities whose Tait ratio ``(rho/rho0)^gamma - 1`` is the given ``q``."""
    return cfg.rho0 * (torch.tensor(q, **F64) + 1.0).pow(1.0 / cfg.gamma)


def test_zero_width_is_the_classic_law() -> None:
    """``pressure_cut_width = 0`` reproduces the hard cut-off bit for bit."""
    cfg = WCSPHConfig(pressure_cut_width=0.0)
    rho = torch.linspace(800.0, 1200.0, 401, **F64)
    rho[200] = cfg.rho0
    torch.testing.assert_close(tait_pressure(rho, cfg), classic_tait(rho, cfg), rtol=0.0, atol=0.0)
    pressure = torch.linspace(-3.0e5, 3.0e5, 601, **F64)
    torch.testing.assert_close(pressure_cut(pressure, 0.0), pressure.clamp_min(0.0),
                               rtol=0.0, atol=0.0)


def test_negative_width_is_rejected() -> None:
    with pytest.raises(ValueError, match="pressure_cut_width"):
        WCSPHConfig(pressure_cut_width=-1.0e-4).validate()


@pytest.mark.parametrize("width", [1.0e-3, 1.0e-4, 1.0e-5])
def test_smooth_cut_bounds_and_keeps_the_order(width: float) -> None:
    """In any pressure unit: between the classic cut and it plus ``width ln 2``, and
    monotone (``eps = 1e-5`` to ``1e-3`` of the bulk modulus for water)."""
    ratio = torch.linspace(-40.0 * width, 40.0 * width, 4001, **F64)
    cut = pressure_cut(ratio, width)
    classic = ratio.clamp_min(0.0)
    # the lower bound holds up to the rounding of ``width * (pressure / width)``
    slack = 4.0 * torch.finfo(torch.float64).eps * ratio.abs()
    assert bool(((cut - classic) >= -slack).all())
    assert bool((cut <= classic + width * LN2).all())
    assert bool((cut[1:] >= cut[:-1]).all())


def test_the_price_at_the_corner() -> None:
    """A particle exactly on the corner carries ``eps B ln 2`` instead of zero."""
    cfg = WCSPHConfig()
    eps = cfg.pressure_cut_width
    assert eps > 0.0, "the rounded corner is the default"
    corner = float(pressure_cut(torch.zeros(1, **F64), eps * cfg.bulk_modulus))
    assert corner == pytest.approx(eps * cfg.bulk_modulus * LN2, rel=1.0e-14)
    pressure = float(tait_pressure(densities_at(cfg, 0.0), cfg))
    assert pressure == pytest.approx(eps * cfg.bulk_modulus * LN2, rel=1.0e-13)
    # 6.19 Pa for water with c0 = 25: 0.63 mm of a water column
    assert pressure < 7.0


def test_one_percent_boundary() -> None:
    """From ``3.7 eps`` on, the smoothed law is within 1 % of the classic one."""
    cfg = WCSPHConfig()
    eps = cfg.pressure_cut_width
    far = torch.tensor([3.7, 10.0, 100.0, 1000.0], **F64) * eps * cfg.bulk_modulus
    width = eps * cfg.bulk_modulus
    assert bool(((pressure_cut(far, width) - far) / far < 0.01).all())
    # the boundary is real: at 3.1 eps the excess is still 1.5 %
    near = torch.tensor([3.1], **F64) * width
    assert float((pressure_cut(near, width) - near) / near) > 0.01
    # in water with c0 = 25 that is 33 Pa: the pressure under 3.4 mm of water
    assert 3.7 * eps * cfg.bulk_modulus == pytest.approx(33.0, rel=0.02)


def test_classic_corner_has_no_derivative() -> None:
    """Negative control: on the corner of the classic law the central difference
    is half the autograd derivative, at every step of the sweep."""
    cfg = WCSPHConfig(pressure_cut_width=0.0)
    rho = densities_at(cfg, 0.0)
    objective = lambda r: tait_pressure(r, cfg).sum()  # noqa: E731
    sweep = fd_sweep(objective, rho, autograd_of(objective, rho))
    assert min(sweep.values()) > 0.25, {f"{s:.0e}": f"{e:.2e}" for s, e in sweep.items()}


@pytest.mark.parametrize("q", [0.0, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-2])
def test_rounded_corner_has_a_derivative(q: float) -> None:
    cfg = WCSPHConfig()
    rho = densities_at(cfg, q)
    objective = lambda r: tait_pressure(r, cfg).sum()  # noqa: E731
    check_gradient(objective, rho, tol=1.0e-8, name=f"dp/drho at q={q:.0e}")


def test_main_law_and_classic_law_agree_away_from_the_corner() -> None:
    """Above 1 % of the pressure the two laws give the same acceleration input."""
    cfg = WCSPHConfig()
    rho = densities_at(cfg, 3.7e-4, 1.0e-3, 1.0e-2, 1.0e-1)
    relative = ((tait_pressure(rho, cfg) - classic_tait(rho, cfg))
                / classic_tait(rho, cfg)).abs()
    assert bool((relative < 0.01).all())
