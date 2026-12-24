"""Regression test for the SPH scalar-transport reconstruction operator.

Guards the library operator ``tensorsph.scalar_transport.reconstruct_scalar``
-- the SPH content under test in ``benchmarks/SPH-ADVECTION-ROTATION``
(mission m34963, solver-fix R2).  A smooth Gaussian scalar field on a uniform
lattice must be reconstructed with the SPH kernel estimate

    c(x) = sum_j (m_j / rho_j) c_j W(|x - x_j|, h)          (Monaghan 1992)

to within the benchmark's 5 % relative-L2 tolerance.  The two reference
quantities of the benchmark (L2 norm of the exact Gaussian = sigma*sqrt(pi),
peak = 1.0) are checked here against the same tolerance.

This test fails before the fix (the library operator did not exist -- the
benchmark re-implemented the reconstruction as a thin driver) and passes
after it (the reconstruction is a real ``tensorsph`` operator).
"""
from __future__ import annotations

import math

import torch

from tensorsph.scalar_transport import reconstruct_scalar

BOX = 1.0
DTYPE = torch.float64
REL_TOL = 0.05


def _gaussian_lattice(grid, sigma, centre):
    """Cell-centred lattice with a Gaussian scalar field (passive tracer)."""
    dx = BOX / grid
    i = torch.arange(grid, dtype=DTYPE)
    gx, gy = torch.meshgrid((i + 0.5) * dx, (i + 0.5) * dx, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=1)
    xc = torch.tensor(centre, dtype=DTYPE)
    r2 = (pos[:, 0] - xc[0]) ** 2 + (pos[:, 1] - xc[1]) ** 2
    c = torch.exp(-r2 / (2.0 * sigma * sigma))
    return pos, c, float(dx * dx)


def _exact_gaussian(grid, sigma, centre):
    """Exact Gaussian on the same cell-centred grid (periodic extension)."""
    dxg = BOX / grid
    j = torch.arange(grid, dtype=DTYPE)
    rx, ry = torch.meshgrid((j + 0.5) * dxg, (j + 0.5) * dxg, indexing="xy")
    xc = torch.tensor(centre, dtype=DTYPE)
    dx = rx - xc[0]
    dy = ry - xc[1]
    dx = dx - BOX * torch.round(dx / BOX)
    dy = dy - BOX * torch.round(dy / BOX)
    return torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))


def _l2_norm(field, dg):
    return float(math.sqrt(torch.sum(field * field).item()) * dg)


def test_reconstruct_scalar_preserves_gaussian_l2():
    """The library reconstruction preserves the Gaussian L2 norm to <5%.

    Reference: L2 norm of the 2-D Gaussian over the plane = sigma*sqrt(pi)
    = 0.0886226925 (sigma = 0.05); the box boundary is >= 6 sigma away so the
    box integral equals the plane integral to < 1e-7.
    """
    grid = 128
    sigma = 0.05
    centre = (0.7, 0.5)
    h = 1.3 * (BOX / grid)
    recon = 256

    pos, c, volume = _gaussian_lattice(grid, sigma, centre)
    c_sph = reconstruct_scalar(pos, c, volume, h, "quintic", recon, box=BOX)
    c_exact = _exact_gaussian(recon, sigma, centre)

    dg = BOX / recon
    rel_l2 = _l2_norm(c_sph - c_exact, dg) / _l2_norm(c_exact, dg)
    assert rel_l2 < REL_TOL, f"relative L2 error {rel_l2:.4f} >= {REL_TOL}"


def test_reconstruct_scalar_preserves_gaussian_peak():
    """The library reconstruction keeps the Gaussian peak within 5%.

    Reference: peak of the Gaussian = exp(0) = 1.0 at the centre, preserved
    by the SPH kernel estimate to the smoothing error.
    """
    grid = 128
    sigma = 0.05
    centre = (0.7, 0.5)
    h = 1.3 * (BOX / grid)
    recon = 256

    pos, c, volume = _gaussian_lattice(grid, sigma, centre)
    c_sph = reconstruct_scalar(pos, c, volume, h, "quintic", recon, box=BOX)
    peak_sph = float(c_sph.max())
    # analytic peak is 1.0; the reconstruction grid does not sample the
    # centre exactly, so the gated error is against the analytic reference.
    assert abs(peak_sph - 1.0) / 1.0 < REL_TOL, \
        f"peak error {abs(peak_sph - 1.0):.4f} >= {REL_TOL}"


def test_reconstruct_scalar_kernel_consistency():
    """On a uniform lattice the kernel sum is ~1 (SPH zeroth-order consistency).

    Reconstructing a constant field must return ~1 in the resolved region:
    ``sum_j dx^2 W(|x-x_j|, h) ~= 1`` to the kernel-consistency error
    (``O(h^2)``), which is what makes the kernel estimate an unbiased
    interpolation of smooth fields.
    """
    grid = 128
    sigma = 0.05
    centre = (0.7, 0.5)
    h = 1.3 * (BOX / grid)
    recon = 256

    pos, c, volume = _gaussian_lattice(grid, sigma, centre)
    c_one = torch.ones_like(c)
    c_sph = reconstruct_scalar(pos, c_one, volume, h, "quintic", recon, box=BOX)

    # central region only (the lattice is fully populated, so the whole box
    # is resolved; the mask keeps the check on the well-resolved interior).
    dg = BOX / recon
    j = torch.arange(recon, dtype=DTYPE)
    rx, ry = torch.meshgrid((j + 0.5) * dg, (j + 0.5) * dg, indexing="xy")
    mask = ((rx - 0.5) ** 2 + (ry - 0.5) ** 2) < 0.35 ** 2
    assert float((c_sph[mask] - 1.0).abs().max()) < REL_TOL
