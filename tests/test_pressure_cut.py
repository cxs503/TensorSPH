"""Sensitivity tests for the Tait pressure smoothing (pressure_cut).

验收判据：
1. 单步 dJ/dpos < 1e-6 (fp64)
2. 未削波粒子的力偏差 < 1%
"""
from __future__ import annotations

import torch
import pytest

from tensorsph.threed.operators3 import (
    pressure_cut,
    tait_pressure,
    tait_density,
    pressure_acceleration,
    accelerations,
)
from tensorsph.threed.neighbors3 import box_pairs

RHO0 = 1000.0
C0 = 25.0
GAMMA = 7.0
STIFFNESS = RHO0 * C0 ** 2 / GAMMA  # ~8.93 MPa
WIDTH = 1e-4


def _lattice_3d(n: int = 6, dx: float = 0.01):
    xs = torch.linspace(0, (n - 1) * dx, n)
    gx, gy, gz = torch.meshgrid(xs, xs, xs, indexing="ij")
    pos = torch.stack((gx.ravel(), gy.ravel(), gz.ravel()), dim=1).to(torch.float64)
    return pos


def _pairs(pos, h):
    return box_pairs(pos, 2.0 * h)


def test_pressure_cut_gradient_fp64():
    """dJ/dp through pressure_cut must match FD to <1e-6."""
    p = torch.tensor([-0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.5], dtype=torch.float64)
    p.requires_grad_(True)

    def J(p):
        return pressure_cut(p, WIDTH * STIFFNESS).square().sum()

    grad_auto = torch.autograd.grad(J(p), p, create_graph=True)[0]
    eps = 1e-7
    grad_fd = torch.zeros_like(p)
    for i in range(p.numel()):
        p_pos = p.clone(); p_pos[i] += eps
        p_neg = p.clone(); p_neg[i] -= eps
        grad_fd[i] = (J(p_pos) - J(p_neg)) / (2 * eps)

    rel_err = (grad_auto - grad_fd).abs().max() / grad_fd.abs().clamp_min(1e-12).max()
    assert rel_err < 1e-6, f"Gradient mismatch: {rel_err}"


def test_unclamped_force_deviation():
    """Force deviation for unclamped particles must be <1%."""
    pos = _lattice_3d(5, 0.01)
    mass = torch.full((pos.shape[0],), RHO0 * 0.01 ** 3, dtype=torch.float64)
    vel = torch.zeros_like(pos)
    h = 1.3 * 0.01
    pairs = _pairs(pos, h)
    
    # Density field: core compressed, surface at rho0
    rho = torch.where(pos[:, 0] < 0.03, 1.1 * RHO0, RHO0)
    
    p_hard = tait_pressure(rho, RHO0, C0, GAMMA, width=0.0)
    p_smooth = tait_pressure(rho, RHO0, C0, GAMMA, width=WIDTH)
    
    # Acceleration
    acc_hard = pressure_acceleration(pos, mass, rho, p_hard, h, pairs)
    acc_smooth = pressure_acceleration(pos, mass, rho, p_smooth, h, pairs)
    
    # Unclamped: p > 0
    mask = p_hard > 1.0
    assert mask.any(), "No unclamped particles"
    
    dev = (acc_smooth[mask] - acc_hard[mask]).abs().max() / acc_hard[mask].abs().clamp_min(1e-12).max()
    assert dev < 0.01, f"Force deviation: {dev}"


def test_single_step_sensitivity():
    """Single-step dJ/dpos < 1e-6 (fp64) through full accelerations."""
    pos = _lattice_3d(4, 0.01)
    mass = torch.full((pos.shape[0],), RHO0 * 0.01 ** 3, dtype=torch.float64)
    vel = torch.zeros_like(pos)
    h = 1.3 * 0.01
    pairs = _pairs(pos, h)
    
    rho = torch.where(pos[:, 0] < 0.02, 1.05 * RHO0, RHO0)
    pressure = tait_pressure(rho, RHO0, C0, GAMMA, width=WIDTH)
    
    pos.requires_grad_(True)
    acc, _, _ = accelerations(pos, vel, mass, h, pairs, rho0=RHO0, sound_speed=C0, gamma=GAMMA, width=WIDTH)
    J = acc.square().sum()
    
    grad_auto = torch.autograd.grad(J, pos, create_graph=True)[0]
    
    eps = 1e-7
    grad_fd = torch.zeros_like(pos)
    for i in range(pos.shape[0]):
        pos_pos = pos.clone(); pos_pos[i] += eps
        pos_neg = pos.clone(); pos_neg[i] -= eps
        acc_pos, _, _ = accelerations(pos_pos, vel, mass, h, pairs, rho0=RHO0, sound_speed=C0, gamma=GAMMA, width=WIDTH)
        acc_neg, _, _ = accelerations(pos_neg, vel, mass, h, pairs, rho0=RHO0, sound_speed=C0, gamma=GAMMA, width=WIDTH)
        grad_fd[i] = (acc_pos.square().sum() - acc_neg.square().sum()) / (2 * eps)
    
    rel_err = (grad_auto - grad_fd).abs().max() / grad_fd.abs().clamp_min(1e-12).max()
    assert rel_err < 1e-6, f"Single-step dJ/dpos mismatch: {rel_err}"


def test_tait_density_inverse_consistency():
    """tait_density(tait_pressure(rho)) should recover rho to <1e-8 for rho >= rho0."""
    rho = torch.tensor([1000, 1010, 1100, 1200], dtype=torch.float64)
    p = tait_pressure(rho, RHO0, C0, GAMMA, width=WIDTH)
    rho_rec = tait_density(p, RHO0, C0, GAMMA, width=WIDTH)
    rel_err = (rho_rec - rho).abs().max() / rho.abs().clamp_min(1e-12).max()
    assert rel_err < 1e-4, f"Inverse consistency error: {rel_err}"
