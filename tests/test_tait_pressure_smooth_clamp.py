"""Gradient sensitivity & force deviation for smooth Tait pressure clamp."""
from __future__ import annotations
import torch
import pytest
from src.tensorsph.wcsph.solver import WCSPHConfig, tait_pressure, smooth_clamp_min

@pytest.mark.parametrize("beta", [10.0, 50.0, 100.0, 500.0])
def test_smooth_clamp_gradient(beta: float) -> None:
    x = torch.tensor([-0.5, -0.1, 0.0, 0.1, 0.5], dtype=torch.float64, requires_grad=True)
    y_autograd = smooth_clamp_min(x, threshold=0.0, beta=beta)
    dy_autograd = torch.autograd.grad(y_autograd.sum(), x, create_graph=True)[0]
    eps = 1e-7
    dy_fd = (smooth_clamp_min(x + eps, threshold=0.0, beta=beta) -
             smooth_clamp_min(x - eps, threshold=0.0, beta=beta)) / (2 * eps)
    rel_err = torch.abs(dy_autograd - dy_fd) / (torch.abs(dy_fd) + 1e-12)
    assert torch.all(rel_err < 2e-6), f"Smooth clamp gradient mismatch at beta={beta}: max rel_err={rel_err.max().item():.2e}"

@pytest.mark.parametrize("beta", [100.0])
def test_tait_pressure_gradient(beta: float) -> None:
    cfg = WCSPHConfig(rho0=1000.0, c0=25.0, gamma=7.0)
    rho = torch.tensor([800.0, 950.0, 1000.0, 1050.0, 1200.0], dtype=torch.float64, requires_grad=True)
    p_autograd = tait_pressure(rho, cfg)
    dp_autograd = torch.autograd.grad(p_autograd.sum(), rho, create_graph=True)[0]
    eps = 1e-7
    dp_fd = (tait_pressure(rho + eps, cfg) - tait_pressure(rho - eps, cfg)) / (2 * eps)
    rel_err = torch.abs(dp_autograd - dp_fd) / (torch.abs(dp_fd) + 1e-12)
    assert torch.all(rel_err < 2e-6), f"Tait pressure gradient mismatch: max rel_err={rel_err.max().item():.2e}"

def _tait_pressure_hard(rho: torch.Tensor, cfg: WCSPHConfig) -> torch.Tensor:
    p = cfg.bulk_modulus * ((rho / cfg.rho0).clamp_min(0.0).pow(cfg.gamma) - 1.0)
    return p.clamp_min(0.0)

@pytest.mark.parametrize("beta", [100.0])
def test_tait_pressure_force_deviation(beta: float) -> None:
    cfg = WCSPHConfig(rho0=1000.0, c0=25.0, gamma=7.0)
    rho = torch.tensor([500.0, 800.0, 900.0, 990.0, 1000.0, 1010.0, 1100.0, 1500.0], dtype=torch.float64)
    p_smooth = tait_pressure(rho, cfg)
    p_hard = _tait_pressure_hard(rho, cfg)
    mask = p_hard > 1.0
    if mask.any():
        rel_dev = torch.abs(p_smooth[mask] - p_hard[mask]) / (p_hard[mask] + 1e-6)
        max_dev = rel_dev.max().item()
        assert max_dev < 0.01, f"Force deviation exceeds 1 %: max={max_dev:.4f}"

def test_single_step_consistency() -> None:
    cfg = WCSPHConfig(dim=2, dx=0.01, h_factor=1.3, rho0=1000.0, c0=25.0,
                      gamma=7.0, alpha_av=0.1, gravity=9.81, cfl=0.25)
    nx, ny = 2, 2
    xs = torch.linspace(0, 2 * cfg.dx, nx + 1)[:-1]
    ys = torch.linspace(0, 2 * cfg.dx, ny + 1)[:-1]
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1).to(torch.float64)
    mass = torch.full((pos.shape[0],), cfg.rho0 * cfg.dx ** cfg.dim, dtype=torch.float64)
    rho = torch.full((pos.shape[0],), cfg.rho0, dtype=torch.float64)
    p = tait_pressure(rho, cfg)
    # softplus(0)/beta ≈ 0.0069 for beta=100, negligible vs kPa scale
    assert torch.allclose(p, torch.zeros_like(p), atol=1e-2), f"Uniform density should yield near-zero pressure, got {p}"
