"""SPH scalar transport: kernel-based reconstruction of a transported scalar field.

The scalar is a *passive tracer*: each particle carries a constant value and is
advected along the prescribed flow (Lagrangian advection).  The field is
reconstructed from the transported particles using the SPH kernel estimate

    c(x) = sum_j (m_j / rho_j) c_j W(|x - x_j|, h)          (Monaghan 1992)

which is the standard SPH "scatter" operation: each particle contributes its
kernel-weighted value to the reconstruction points inside its (compact)
support, with the periodic minimum-image convention for a periodic box.

This module provides the reconstruction operator -- the SPH content under
test in the advection/transport benchmarks (e.g.
``benchmarks/SPH-ADVECTION-ROTATION``).  The advection (time integration of
the prescribed flow) is a standard numerical method and is left to the
caller; the reconstruction is the SPH-specific part and lives here so that
the benchmarks exercise a real library operator rather than a re-implemented
driver.

The kernel and its support/normalisation are those of
:mod:`tensorsph.wcsph.kernels` (``kernel_value``, ``SUPPORT_FACTOR``); the
periodic minimum-image convention is the same wrap used throughout the
verification ladder.
"""
from __future__ import annotations

import math

import torch

from .wcsph import kernels

__all__ = ["reconstruct_scalar"]

DTYPE = torch.float64


def reconstruct_scalar(pos, c, volume, h, kernel, grid, box=1.0):
    """SPH reconstruction ``c(x) = sum_j volume_j c_j W(|x-x_j|, h)`` on a grid.

    Parameters
    ----------
    pos : (N, 2) tensor
        Particle positions (already advected to the reconstruction time).
    c : (N,) tensor
        Scalar values carried by the particles (passive tracer: constant
        along the trajectory).
    volume : float or (N,) tensor
        Particle volume ``m_j / rho_j``.  A float means a uniform lattice
        (``volume = dx^2`` in 2-D); a tensor allows per-particle volumes.
    h : float
        Smoothing length.
    kernel : str
        Kernel name (``'quintic'``, ``'gaussian'``, ``'wendland'``) -- see
        :mod:`tensorsph.wcsph.kernels`.
    grid : int
        Number of grid cells per side; the reconstruction grid is
        ``[0, box]^2`` with ``grid`` cells (cell-centred).
    box : float
        Periodic box side (default 1.0).

    Returns
    -------
    (grid, grid) tensor
        Reconstructed scalar field on the grid.

    Notes
    -----
    * The reconstruction is the standard SPH kernel estimate
      ``c(x) = sum_j (m_j/rho_j) c_j W`` (Monaghan 1992).  On a uniform
      lattice ``sum_j dx^2 W ~= 1`` to the kernel-consistency error, so the
      estimate is unbiased to ``O(h^2)``; the residual smoothing (peak
      reduction) is the expected SPH reconstruction error and is what the
      advection/transport benchmarks measure against their closed-form
      references.
    * The periodic minimum-image convention is applied to both the particle
      positions (``pos`` is expected already wrapped to ``[0, box)``) and the
      reconstruction-cell offsets, so the field is the periodic extension.
    """
    dtype = pos.dtype
    dxg = box / grid
    support = kernels.SUPPORT_FACTOR[kernel] * h
    win = int(math.ceil(support / dxg)) + 1

    ix = torch.floor(pos[:, 0] / dxg).long()
    iy = torch.floor(pos[:, 1] / dxg).long()
    if isinstance(volume, (float, int)):
        weight = torch.full_like(c, float(volume))
    else:
        weight = volume

    c_flat = torch.zeros(grid * grid, dtype=dtype)
    for ox in range(-win, win + 1):
        gx = (ix + ox) % grid
        for oy in range(-win, win + 1):
            gy = (iy + oy) % grid
            px = (gx + 0.5) * dxg
            py = (gy + 0.5) * dxg
            dxm = px - pos[:, 0]
            dym = py - pos[:, 1]
            dxm = dxm - box * torch.round(dxm / box)
            dym = dym - box * torch.round(dym / box)
            r = torch.sqrt(dxm * dxm + dym * dym)
            w = kernels.kernel_value(r, h, 2, kernel)
            flat = gy * grid + gx
            c_flat.index_add_(0, flat, weight * c * w)
    return c_flat.reshape(grid, grid)
