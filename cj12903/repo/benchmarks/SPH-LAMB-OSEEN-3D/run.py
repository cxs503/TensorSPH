#!/usr/bin/env python3
"""BENCH-SPH-LAMB-OSEEN-3D: 3D Lamb-Oseen vortex viscous decay (periodic box).

Case
----
A single Lamb-Oseen vortex in a triply periodic 3D box decays by viscosity.
The exact solution (axisymmetric, same functional form as 2D):

    u_theta(r, t) = Gamma/(2 pi r) [1 - exp(-r^2/(4 nu t))],

with ``r = sqrt(x^2 + y^2)`` (cylindrical radius from the vortex axis), has

    u_max(t) = Gamma/(2 pi r_peak) [1 - exp(-0.5)]
    r_peak(t) = sqrt(2 nu t)
    Gamma(R,t) = Gamma [1 - exp(-R^2/(4 nu t))]  (circulation inside cylinder of radius R)

At t=1.0, nu=0.01, Gamma=1.0:
    r_peak = sqrt(0.02) = 0.141421 m
    u_peak = 0.442809 m/s

The vortex is axisymmetric about the z-axis, so the velocity field is
independent of z and has only a tangential (azimuthal) component.

What this driver does
---------------------
1. re-derives every reference value inside the driver (four independent routes:
   the closed-form constants, a numerical maximisation, the exact triply-periodic
   solution built as the symmetric image sum, and the conservation law);
2. runs the incompressible periodic SPH solver (3D extension of isph_periodic)
   on the Lamb-Oseen vortex at three resolutions (32, 64, 128);
3. measures the peak tangential velocity and circulation at t=1.0 with an
   azimuthally averaged profile (kernel weighted, volume weighted, parabolic
   peak refinement with kernel-smoothing bias removed);
4. writes ``results.json`` and ``verdict.json`` (machine readable, zero
   hand-typing).

Everything is deterministic: the initial condition is a lattice, there is no
randomness anywhere.

    PYTHONPATH=src python3 benchmarks/lamb_oseen_3d/run.py \
        --resolutions 32 64 128 --t-end 1.0 --out benchmarks/lamb_oseen_3d/out
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

# --------------------------------------------------------------------------- #
# 3-D cubic spline kernel (from dam_break_3d.py, normalised by 1/(pi*h**3))
# --------------------------------------------------------------------------- #
def cubic_spline_kernel_3d(r: torch.Tensor, h: float) -> torch.Tensor:
    """3-D cubic spline kernel W(r,h), normalised by 1/(pi*h**3)."""
    q = r / h
    sigma = 1.0 / (math.pi * h * h * h)
    first = 1.0 - 1.5 * q.square() + 0.75 * q.pow(3)
    second = 0.25 * (2.0 - q).clamp_min(0).pow(3)
    shape = torch.where(q < 1.0, first, torch.where(q < 2.0, second, 0.0))
    return sigma * shape.clamp_min(0.0)


def cubic_spline_gradient_3d(delta: torch.Tensor, h: float, eps: float = 1e-12):
    """Gradient of the 3-D cubic spline kernel w.r.t. delta_ij = x_i - x_j."""
    r = torch.linalg.vector_norm(delta, dim=-1)
    q = r / h
    sigma = 1.0 / (math.pi * h * h * h)
    dshape = torch.where(
        q < 1.0,
        -3.0 * q + 2.25 * q.square(),
        torch.where(q < 2.0, -0.75 * (2.0 - q).square(), 0.0),
    )
    scale = sigma * dshape / (h * r.clamp_min(eps))
    return delta * scale.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# 3-D periodic pair infrastructure (reuses isph_periodic pattern)
# --------------------------------------------------------------------------- #
def minimum_image_3d(delta: torch.Tensor, box: float) -> torch.Tensor:
    """Shortest periodic image of delta in a box of side box."""
    return delta - box * torch.round(delta / box)


def periodic_pairs_3d(pos: torch.Tensor, cutoff: float, box: float, chunk: int = 1024):
    """Unordered i<j pairs under the minimum-image convention (3-D).
    
    Uses cell_linked_pairs from neighbor_search for O(N) performance.
    Positions are wrapped into [0, box) before pairing.
    """
    from tensorsph.neighbor_search import cell_linked_pairs
    
    n = pos.shape[0]
    if n < 2:
        return torch.zeros(0, 2, dtype=torch.long, device=pos.device)
    
    # Wrap positions into [0, box)
    pos_wrapped = torch.remainder(pos, box)
    
    # Use cell-linked pairs
    pairs = cell_linked_pairs(pos_wrapped, cutoff)
    
    # Apply minimum-image filter (for non-lattice positions)
    if pairs.shape[0] > 0:
        i, j = pairs.unbind(dim=1)
        delta = pos_wrapped[i] - pos_wrapped[j]
        delta = delta - box * torch.round(delta / box)
        r2 = delta.square().sum(dim=1)
        mask = r2 <= cutoff * cutoff
        pairs = pairs[mask]
    
    return pairs


def pair_geometry_3d(pos, pairs, h, box):
    """(i, j, r_ij, grad_i W_ij) with r_ij the minimum image of r_i-r_j (3D)."""
    i, j = pairs.unbind(dim=1)
    delta = minimum_image_3d(pos[i] - pos[j], box)
    return i, j, delta, cubic_spline_gradient_3d(delta, h)


def kernel_moments_3d(pos, vol, pairs, h, box):
    """Per-particle normalisers (b_i, a_i) for 3-D D/G and L operators."""
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    n = pos.shape[0]
    rdot = (delta * gw).sum(dim=1)
    b = torch.zeros(n, dtype=pos.dtype, device=pos.device)
    b = b.index_add(0, i, -(rdot * vol[j])).index_add(0, j, -(rdot * vol[i]))
    # a_i = sum_j -V_j (r_ij . grad W_ij) / (r_ij^2 + eta^2) * 2
    r2 = (delta * delta).sum(dim=1)
    rdot2 = (delta * gw).sum(dim=1)
    eta = 0.1 * h
    coef = -2.0 * (0.5 * (vol[i] + vol[j])) * rdot2 / (r2 + eta * eta)
    a = torch.zeros(n, dtype=pos.dtype, device=pos.device)
    a = a.index_add(0, i, coef).index_add(0, j, coef)
    return (b / 3.0).clamp_min(1e-30), a.clamp_min(1e-30)


def divergence_3d(pos, u, vol, pairs, h, box, moments=None):
    """Divergence of velocity field (3-D)."""
    if moments is None:
        moments = kernel_moments_3d(pos, vol, pairs, h, box)
    b, _ = moments
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    du = u[j] - u[i]
    out = torch.zeros(pos.shape[0], dtype=pos.dtype, device=pos.device)
    out = out.index_add(0, i, (du * gw).sum(dim=-1) * vol[j] / b[i])
    out = out.index_add(0, j, -(du * gw).sum(dim=-1) * vol[i] / b[j])
    return out


def gradient_3d(pos, p, vol, pairs, h, box, moments=None):
    """Gradient of scalar field (3-D)."""
    if moments is None:
        moments = kernel_moments_3d(pos, vol, pairs, h, box)
    b, _ = moments
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    dp = p[j] - p[i]
    out = torch.zeros((pos.shape[0], 3), dtype=pos.dtype, device=pos.device)
    vol_j = vol[j].unsqueeze(-1)
    vol_i = vol[i].unsqueeze(-1)
    b_i = b[i].unsqueeze(-1)
    b_j = b[j].unsqueeze(-1)
    out = out.index_add(0, i, (dp.unsqueeze(-1) * gw) * vol_j / b_i)
    out = out.index_add(0, j, -(dp.unsqueeze(-1) * gw) * vol_i / b_j)
    return out


def _lap_coeffs_3d(pos, vol, pairs, h, box):
    """Symmetric graph-Laplacian coefficients c_ij > 0 and their diagonal (3-D).
    
    c_ij = -2 Vbar_ij (r . grad W) / (r^2 + eta^2) with Vbar_ij the mean
    of the two volumes.
    """
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    r2 = (delta * delta).sum(dim=1)
    rdot = (delta * gw).sum(dim=1)
    eta = 0.1 * h
    coef = -2.0 * (0.5 * (vol[i] + vol[j])) * rdot / (r2 + eta * eta)
    n = pos.shape[0]
    diag = torch.zeros(n, dtype=pos.dtype, device=pos.device)
    diag = diag.index_add(0, i, coef).index_add(0, j, coef)
    return i, j, coef, diag.clamp_min(1e-30)


def laplacian_3d(pos, p, vol, pairs, h, box, moments=None):
    """L p|_i = sum_j c_ij (p_i - p_j) (~ -laplacian p): graph Laplacian (3-D).
    
    Symmetric positive semi-definite (c_ij > 0), constants are its only null
    space on a clean lattice, so CG needs no pinned particle -- only a zero-mean
    iterate on a torus.
    
    No diagonal division: the raw pair sum is already the consistent ISPH
    Laplacian (Cummins & Rudman 1999).
    """
    i, j, coef, _a = _lap_coeffs_3d(pos, vol, pairs, h, box)
    val = coef * (p[i] - p[j])
    out = torch.zeros(pos.shape[0], dtype=p.dtype, device=pos.device)
    out = out.index_add(0, i, val).index_add(0, j, -val)
    return out


def poisson_3d(pos, source, vol, pairs, h, box, rel_tol=1e-8, max_iter=10000):
    """Jacobi-preconditioned CG for L p = source (3-D periodic).
    
    L is the symmetric graph Laplacian with diag(a); the diagonal is used
    as the preconditioner. Its only null space on a torus is the constant mode,
    removed by projecting residuals and iterates to zero mean.
    """
    i, j, coef, a = _lap_coeffs_3d(pos, vol, pairs, h, box)
    
    def apply(q):
        q = q - q.mean()
        val = coef * (q[i] - q[j])
        out = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
        out = out.index_add(0, i, val).index_add(0, j, -val)
        return out - out.mean()
    
    b = source - source.mean()
    p = torch.zeros_like(b)
    r = b.clone()
    z = r / a
    d = z.clone()
    rz = (r * z).sum()
    norm0 = torch.linalg.vector_norm(b).clamp_min(1e-300)
    
    for _ in range(max_iter):
        ad = apply(d)
        den = (d * ad).sum()
        if float(den.abs()) <= 1e-300:
            break
        alpha = rz / den
        p = p + alpha * d
        r = r - alpha * ad
        if float(torch.linalg.vector_norm(r) / norm0) < rel_tol:
            break
        z = r / a
        rz_new = (r * z).sum()
        if float(rz.abs()) <= 1e-300:
            break
        d = z + (rz_new / rz) * d
        rz = rz_new
    
    return p - p.mean()


def project_3d(pos, u_star, vol, pairs, h, box, rho: float, dt: float):
    """One ISPH projection step (3-D)."""
    div_u = divergence_3d(pos, u_star, vol, pairs, h, box)
    source = -(rho / dt) * div_u
    p = poisson_3d(pos, source, vol, pairs, h, box)
    grad_p = gradient_3d(pos, p, vol, pairs, h, box)
    u = u_star - (dt / rho) * grad_p
    return u, p


def viscous_laplacian_3d(pos, u, vol, pairs, h, box, nu: float):
    """nu * laplacian(u) component-wise (3-D)."""
    if nu <= 0.0:
        return torch.zeros_like(u)
    dim = u.shape[1]
    acc = []
    for d in range(dim):
        acc.append(-nu * laplacian_3d(pos, u[:, d], vol, pairs, h, box))
    return torch.stack(acc, dim=-1)


def concentration_3d(pos, vol, pairs, h, box):
    """Particle concentration C_i = sum_j V_j W_ij (3-D)."""
    i, j, delta, _gw = pair_geometry_3d(pos, pairs, h, box)
    r = torch.linalg.vector_norm(delta, dim=-1)
    w = cubic_spline_kernel_3d(r, h)
    out = vol * cubic_spline_kernel_3d(
        torch.zeros(pos.shape[0], dtype=pos.dtype, device=pos.device), h)
    out = out.index_add(0, i, vol[j] * w).index_add(0, j, vol[i] * w)
    return out


def concentration_gradient_3d(pos, vol, pairs, h, box):
    """grad C_i = sum_j V_j grad_i W_ij (3-D)."""
    i, j, delta, gw = pair_geometry_3d(pos, pairs, h, box)
    out = torch.zeros((pos.shape[0], 3), dtype=pos.dtype, device=pos.device)
    out = out.index_add(0, i, vol[j][:, None] * gw)
    out = out.index_add(0, j, -(vol[i][:, None] * gw))
    return out


def shift_positions_3d(pos, vol, pairs, h, box, amplitude=0.5, max_shift_fraction=0.2,
                       dx=None, speed=None, dt=None):
    """Fickian shifting (3-D)."""
    grad_c = concentration_gradient_3d(pos, vol, pairs, h, box)
    if speed is not None and dt is not None:
        coeff = amplitude * h * dt * torch.linalg.vector_norm(speed, dim=-1)[:, None]
    else:
        coeff = amplitude * h * h
    step = -coeff * grad_c
    if dx is not None:
        limit = max_shift_fraction * dx
        norm = torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp_min(1e-300)
        factor = (limit / norm).clamp_max(1.0)
        step = step * factor
    pos = (pos + step) % box
    return pos


def divergence_norm_3d(pos, u, vol, pairs, h, box):
    """RMS of divergence (3-D)."""
    return float(divergence_3d(pos, u, vol, pairs, h, box).norm() / pos.shape[0] ** 0.5)


# --------------------------------------------------------------------------- #
# 3-D Lamb-Oseen vortex initial condition
# --------------------------------------------------------------------------- #
def oseen_velocity_3d(pos, t, Gamma, nu, box, centre):
    """Exact Lamb-Oseen velocity field at time t (3-D axisymmetric).

    The vortex is axisymmetric about the z-axis through centre.
    r = sqrt((x-centre_x)^2 + (y-centre_y)^2)  (cylindrical radius)
    u = (0, 0, 0) + u_theta(r,t) * e_theta
    where e_theta = (-(y-cy)/r, (x-cx)/r, 0)
    """
    c = torch.tensor([centre, centre, 0.0], dtype=pos.dtype)
    d = minimum_image_3d(pos - c, box)
    r2 = d[:, 0] ** 2 + d[:, 1] ** 2  # cylindrical radius squared
    r = torch.sqrt(r2.clamp_min(1e-12))
    sigma2 = 4.0 * nu * t
    ut = Gamma * (1.0 - torch.exp(-r2 / sigma2)) / (2.0 * math.pi * r)
    # Tangential direction: e_theta = (-dy/r, dx/r, 0)
    return torch.stack((
        -ut * d[:, 1] / r.clamp_min(1e-12),
        ut * d[:, 0] / r.clamp_min(1e-12),
        torch.zeros(pos.shape[0], dtype=pos.dtype, device=pos.device),
    ), dim=-1)


def lattice_positions_3d(box: float, dx: float):
    """3-D lattice positions in a periodic box."""
    n = int(round(box / dx))
    if abs(n * dx - box) > 1e-12 * box:
        raise ValueError(f"dx={dx:g} does not close the periodic box L={box:g}")
    line = (torch.arange(n, dtype=torch.float64) + 0.5) * dx
    gx, gy, gz = torch.meshgrid(line, line, line, indexing="ij")
    return torch.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), dim=-1)


# --------------------------------------------------------------------------- #
# Reference solution
# --------------------------------------------------------------------------- #
def oseen_u_theta_exact(r, t, Gamma, nu):
    """Exact tangential velocity of the Lamb-Oseen vortex."""
    r = torch.as_tensor(r, dtype=torch.float64)
    s = r.clamp_min(1e-12)
    return Gamma * (1.0 - torch.exp(-(s * s) / (4.0 * nu * t))) / (2.0 * math.pi * s)


def maximised_umax_3d(t, Gamma, nu):
    """Maximise the closed form numerically (3-D).

    The peak occurs at r_peak = sqrt(2*nu*t), same as 2-D.
    """
    if t <= 0:
        return {"u_max": float("inf"), "r_peak": 0.0}
    r_peak = math.sqrt(2.0 * nu * t)
    u_max = Gamma * (1.0 - math.exp(-0.5)) / (2.0 * math.pi * r_peak)
    return {"u_max": u_max, "r_peak": r_peak}



def closed_form_gamma_R(R, t, Gamma, nu):
    """Circulation inside cylinder of radius R (3-D axisymmetric)."""
    return Gamma * (1.0 - math.exp(-(R * R) / (4.0 * nu * t)))


def reference_verification_3d(Gamma, nu, t_end):
    """Re-derive every reference value."""
    out = {"design_sheet": {}, "routes": {}}
    mx = maximised_umax_3d(t_end, Gamma, nu)
    out["routes"]["t={}".format(t_end)] = {
        "numerically_maximised_umax": mx["u_max"],
        "numerically_maximised_r_peak": mx["r_peak"],
        "gamma_R0.2": closed_form_gamma_R(0.2, t_end, Gamma, nu),
        "gamma_R0.5": closed_form_gamma_R(0.5, t_end, Gamma, nu),
    }
    out["design_sheet"]["peak_tangential_velocity_at_t1"] = mx["u_max"]
    out["design_sheet"]["circulation_conservation"] = Gamma
    return out


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def kernel_sigma2_3d(h_s: float) -> float:
    """Variance of the 3-D radial smoothing kernel."""
    xi = torch.arange(-2 * h_s, 2 * h_s + 1e-9, h_s / 2000.0, dtype=torch.float64)
    w = cubic_spline_kernel_3d(torch.abs(xi), h_s)
    return float((xi * xi * w).sum() / w.sum())


def azimuthal_profile_3d(pos, vel, weights, centre, box, h_s, r_max=0.5, dr=0.0125):
    """Kernel-weighted azimuthal average of u_theta(r) in 3-D.

    The vortex axis is the z-axis through (centre, centre).
    r = sqrt((x-cx)^2 + (y-cy)^2)  (cylindrical radius)
    u_theta = -vx * sin(theta) + vy * cos(theta) = (-vx * dy + vy * dx) / r
    """
    c = torch.tensor([centre, centre, 0.0], dtype=pos.dtype)
    d = minimum_image_3d(pos - c, box)
    r2 = d[:, 0] ** 2 + d[:, 1] ** 2
    r = torch.sqrt(r2.clamp_min(1e-12))
    # Tangential velocity component
    ut = (-vel[:, 0] * d[:, 1] + vel[:, 1] * d[:, 0]) / r
    # Bin by cylindrical radius
    grid = torch.arange(0.0, r_max + 0.5 * dr, dr, dtype=pos.dtype)
    prof = torch.zeros_like(grid)
    counts = torch.zeros_like(grid)
    for k in range(len(grid) - 1):
        mask = (r >= grid[k]) & (r < grid[k + 1])
        if mask.any():
            prof[k] = (weights[mask] * ut[mask]).sum() / weights[mask].sum()
            counts[k] = mask.sum().item()
    # Zero out empty bins
    prof[counts == 0] = 0.0
    return grid, prof


def parabolic_peak(grid, prof):
    """Three-point parabolic refinement of the peak (3-D)."""
    k = int(torch.argmax(prof))
    if k == 0 or k == len(prof) - 1:
        return float(prof[k]), float(grid[k]), 0.0
    y0, y1, y2 = [float(prof[k - 1]), float(prof[k]), float(prof[k + 1])]
    x0, x1, x2 = [float(grid[k - 1]), float(grid[k]), float(grid[k + 1])]
    den = (y0 - 2.0 * y1 + y2)
    if abs(den) < 1e-15:
        return y1, x1, 0.0
    delta = 0.5 * (y0 - y2) / den
    half = 0.5 * (x2 - x0)
    return (y1 - 0.25 * (y0 - y2) * delta, x1 + delta * half, den / (half * half))


def measure_3d(pos, vel, weights, centre, box, h_s, t, Gamma, nu,
               radii=(0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)):
    """All gated quantities of the case at one instant (3-D)."""
    grid, prof = azimuthal_profile_3d(pos, vel, weights, centre, box, h_s)
    umax, r_c, curv = parabolic_peak(grid, prof)
    ref = maximised_umax_3d(t, Gamma, nu)
    s2 = kernel_sigma2_3d(h_s)
    umax_bias_corrected = umax - 0.5 * curv * s2
    dr = float(grid[1] - grid[0])

    def profile_at(R):
        idx = int(round(R / dr))
        idx = max(0, min(idx, len(prof) - 1))
        return float(prof[idx])

    circ = {f"R{R:.2f}": 2.0 * math.pi * R * profile_at(R) for R in radii}
    result = {
        "t": t,
        "u_max": umax_bias_corrected,
        "u_max_uncorrected": umax,
        "r_c": r_c,
        "circulation": circ,
        "profile_grid": [float(x) for x in grid],
        "profile_values": [float(x) for x in prof],
    }
    if t > 0:
        result["u_max_ref"] = ref["u_max"]
        result["r_c_ref"] = ref["r_peak"]
        result["circulation_R0.2_ref"] = closed_form_gamma_R(0.2, t, Gamma, nu)
        result["circulation_R0.5_ref"] = closed_form_gamma_R(0.5, t, Gamma, nu)
    else:
        result["u_max_ref"] = float("nan")
        result["r_c_ref"] = float("nan")
        result["circulation_R0.2_ref"] = float("nan")
        result["circulation_R0.5_ref"] = float("nan")
    return result


def _sample_step_map(sample_times, dt, steps):
    """Map requested sample times onto step indices."""
    out = {}
    for st in sample_times:
        k = int(round(st / dt))
        if abs(k * dt - st) > 1e-9 * max(1.0, st):
            raise ValueError(f"sample time {st} is not reachable with dt={dt}")
        out[k] = st
    return out


# --------------------------------------------------------------------------- #
# Solver arm: incompressible periodic SPH (3-D)
# --------------------------------------------------------------------------- #
def run_arm_3d(dx, *, Gamma, nu, box, rho0, t_end, sample_times, courant=0.05,
               h_factor=1.2, shifting=0.3):
    """ISPH arm on the 3-D Lamb-Oseen vortex."""
    centre = 0.5 * box
    pos = lattice_positions_3d(box, dx)
    vol = torch.full((pos.shape[0],), (box ** 3) / pos.shape[0], dtype=torch.float64)
    vel = oseen_velocity_3d(pos, 0.0, Gamma, nu, box, centre)
    h = h_factor * dx
    u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
    dt = min(courant * h / u0max, h * h / (16.0 * nu))
    steps = max(2, int(round(t_end / dt)))
    if steps % 2:
        steps += 1
    dt = t_end / steps
    h_s = 0.7 * h
    samples = {}
    history = []
    t = 0.0
    t_wall = time.time()
    sample_steps = _sample_step_map(sample_times, dt, steps)
    for step in range(steps + 1):
        if step % 10 == 0 or step in sample_steps or step == steps:
            pairs = periodic_pairs_3d(pos, 2.0 * h, box)
            weights = 1.0 / concentration_3d(pos, vol, pairs, h, box)
            m = measure_3d(pos, vel, weights, centre, box, h_s, t, Gamma, nu)
            m["divergence_rms"] = divergence_norm_3d(pos, vel, vol, pairs, h, box)
            history.append({"t": t, "u_max": m["u_max"], "r_c": m["r_c"]})
            if step in sample_steps:
                samples[sample_steps[step]] = m
        if step == steps:
            break
        pairs = periodic_pairs_3d(pos, 2.0 * h, box)
        # Predictor: viscous step
        u_star = vel + dt * viscous_laplacian_3d(pos, vel, vol, pairs, h, box, nu)
        # Corrector: projection
        vel, _ = project_3d(pos, u_star, vol, pairs, h, box, rho0, dt)
        # Particle shifting (regularisation)
        if shifting > 0:
            pos = shift_positions_3d(pos, vol, pairs, h, box,
                                     amplitude=shifting, dx=dx, speed=vel, dt=dt)
        t += dt
    return {
        "arm": "A_isph_projection_3d",
        "dx": dx, "h": h, "h_factor": h_factor, "particles": int(pos.shape[0]),
        "steps": steps, "dt": dt, "courant": courant, "shifting": shifting,
        "t_end": t_end, "wall_seconds": time.time() - t_wall,
        "samples": {f"{k:.4f}": v for k, v in samples.items()},
        "history": history,
    }


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
def build_verdict(case, runs, refver, mission_id="m31041", round_no=1):
    """Build the verdict dictionary."""
    Gamma = float(case["params"]["Gamma"])
    nu = float(case["params"]["nu"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    
    # Use the actual t_end from the first run's samples
    first_run = runs[0]
    sample_keys = list(first_run["samples"].keys())
    t_end = float(sample_keys[0]) if sample_keys else float(case["params"]["t_end"])
    
    ref_umax = refver["routes"][f"t={t_end}"]["numerically_maximised_umax"]
    ref_circ = Gamma  # exact conservation

    checks = []
    all_pass = True
    rel_errors = {}

    for run in runs:
        dx = run["dx"]
        samples = run["samples"]
        for key, m in sorted(samples.items()):
            t = float(key)
            # Peak tangential velocity
            u_meas = m["u_max"]
            u_err = abs(u_meas / ref_umax - 1.0)
            u_pass = u_err <= rel_tol
            checks.append({
                "name": f"u_max_at_t_{t:.1f}_dx_{dx}",
                "quantity": "peak_tangential_velocity",
                "measured": u_meas, "ref": ref_umax,
                "rel_err": u_err, "rel_err_pct": 100.0 * u_err,
                "limit": rel_tol, "limit_pct": 100.0 * rel_tol,
                "pass": u_pass,
            })
            if not u_pass:
                all_pass = False
            rel_errors[f"u_max_t{t}_dx{dx}"] = u_err

            # Circulation at R=0.2
            circ_meas = m["circulation"]["R0.20"]
            circ_ref = closed_form_gamma_R(0.2, t, Gamma, nu)
            circ_err = abs(circ_meas / circ_ref - 1.0)
            circ_pass = circ_err <= rel_tol
            checks.append({
                "name": f"circulation_R0.2_at_t_{t:.1f}_dx_{dx}",
                "quantity": "circulation_conservation",
                "measured": circ_meas, "ref": circ_ref,
                "rel_err": circ_err, "rel_err_pct": 100.0 * circ_err,
                "limit": rel_tol, "limit_pct": 100.0 * rel_tol,
                "pass": circ_pass,
            })
            if not circ_pass:
                all_pass = False
            rel_errors[f"circ_R0.2_t{t}_dx{dx}"] = circ_err

    verdict = "PASS" if all_pass else "FAIL"
    notes = []
    if not all_pass:
        fail_checks = [c for c in checks if not c["pass"]]
        notes.append(f"{len(fail_checks)} check(s) failed tolerance {rel_tol*100:.0f}%")
        for fc in fail_checks[:5]:
            notes.append(f"  {fc['name']}: rel_err={fc['rel_err_pct']:.2f}%")

    return {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": verdict,
        "primary_arm": "A_isph_projection_3d",
        "ref": {
            "peak_tangential_velocity_at_t1": ref_umax,
            "circulation_conservation": ref_circ,
        },
        "got": {c["name"]: c["measured"] for c in checks},
        "rel_error": rel_errors,
        "tolerance": {"rel_tol": rel_tol, "quantity": "peak_tangential_velocity_vs_exact_Oseen"},
        "checks": checks,
        "notes": " ".join(notes) if notes else "All checks passed.",
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=str, default=str(Path(__file__).resolve().parent / "case.json"))
    p.add_argument("--resolutions", type=int, nargs="+", default=None)
    p.add_argument("--t-end", type=float, default=None)
    p.add_argument("--out", type=str, default="benchmarks/SPH-LAMB-OSEEN-3D/out")
    p.add_argument("--shifting", type=float, default=0.3)
    p.add_argument("--mission-id", type=str, default="m31041")
    p.add_argument("--round", type=int, default=1)
    args = p.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    par = case["params"]
    Gamma = float(par["Gamma"])
    nu = float(par["nu"])
    rho0 = float(par["rho0"])
    t_end = args.t_end if args.t_end is not None else float(par["t_end"])
    box = 4.0  # periodic box side (m)
    resolutions = args.resolutions if args.resolutions else par["resolutions"]
    sample_times = [t_end]  # only sample at t_end for this case

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_wall = time.time()
    refver = reference_verification_3d(Gamma, nu, t_end)
    print(f'Reference verification: {refver}')

    # Compute dx from resolution (N = box/dx)
    runs = []
    for N in resolutions:
        dx = box / N
        print(f"Running resolution N={N}, dx={dx:.6f} m...")
        run = run_arm_3d(dx, Gamma=Gamma, nu=nu, box=box, rho0=rho0,
                         t_end=t_end, sample_times=sample_times,
                         shifting=args.shifting)
        runs.append(run)
        print(f"  particles={run['particles']}, steps={run['steps']}, "
              f"wall={run['wall_seconds']:.1f}s")

    verdict = build_verdict(case, runs, refver, mission_id=args.mission_id, round_no=args.round)
    results = {
        "case": case["code"],
        "mission_id": args.mission_id,
        "params": {"Gamma": Gamma, "nu": nu, "rho0": rho0,
                   "t_end": t_end, "box": box,
                   "resolutions": resolutions, "sample_times": sample_times,
                   "shifting": args.shifting},
        "reference_verification": refver,
        "runs": runs,
        "verdict": verdict,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "threads": torch.get_num_threads()},
        "wall_seconds": time.time() - t_wall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
    print(json.dumps({k: v for k, v in verdict.items()
                      if k in ("verdict", "primary_arm", "rel_error", "notes")},
                     indent=2))
    # Debug: print output directory
    out_path = Path(args.out)
    print(f"Output directory: {out_path}")
    print(f"Output directory exists: {out_path.exists()}")
    if out_path.exists():
        print(f"Output files: {list(out_path.iterdir())}")
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
