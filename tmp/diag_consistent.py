#!/usr/bin/env python3
"""Test: does the consistent operator L = -div(grad) fix the instability?"""
import sys, math, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "SPH-VORTEX-RING-3D"))
import torch
torch.set_default_dtype(torch.float64)
import run as R

box = 1.0
Rr, r0, Gamma, nu, rho0 = 0.1, 0.01, 1.0, 0.01, 1000.0

def consistent_laplacian(pos, p, vol, pairs, h, box):
    """L p = -div(grad p), the consistent composition (double sum)."""
    n = pos.shape[0]
    b, _ = R.kernel_moments_3d(pos, vol, pairs, h, box)
    # grad p for all particles
    gp = R.gradient_3d(pos, p, vol, pairs, h, box)
    # div(grad p)
    dgp = R.divergence_3d(pos, gp, vol, pairs, h, box)
    return -dgp

def short_run_consistent(dx, n_steps, courant=0.05, h_factor=1.2, shifting=0.3,
                         rel_tol=1e-8, max_iter=5000, label=""):
    t0 = time.time()
    pos = R.lattice_positions_3d(box, dx)
    vol = torch.full((pos.shape[0],), box**3/pos.shape[0], dtype=torch.float64)
    vel = R.vortex_ring_velocity_3d(pos, box, Rr, r0, Gamma)
    h = h_factor*dx
    u0max = float(torch.linalg.vector_norm(vel, dim=-1).max())
    dt = min(courant*h/u0max, h*h/(16.0*nu))
    t = 0.0
    umax_hist = [u0max]
    for step in range(n_steps):
        pairs = R.periodic_pairs_3d(pos, 2.0*h, box)
        u_star = vel + dt * R.viscous_laplacian_3d(pos, vel, vol, pairs, h, box, nu)
        div_u = R.divergence_3d(pos, u_star, vol, pairs, h, box)
        source = -(rho0/dt)*div_u
        # CG with the consistent Laplacian
        i, j, coef, a = R._lap_coeffs_3d(pos, vol, pairs, h, box)
        def apply(q):
            q = q - q.mean()
            return consistent_laplacian(pos, q, vol, pairs, h, box) - consistent_laplacian(pos, q, vol, pairs, h, box).mean()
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
        p = p - p.mean()
        grad_p = R.gradient_3d(pos, p, vol, pairs, h, box)
        vel = u_star - (dt/rho0)*grad_p
        if shifting > 0:
            pos = R.shift_positions_3d(pos, vol, pairs, h, box, amplitude=shifting, dx=dx, speed=vel, dt=dt)
        t += dt
        umax_hist.append(float(torch.linalg.vector_norm(vel, dim=-1).max()))
    print(f"{label:22s} dx={dx:.3f} N={pos.shape[0]:5d} steps={n_steps} dt={dt:.2e} "
          f"u_max: {umax_hist[0]:.3f} -> {umax_hist[-1]:.3f} (peak {max(umax_hist):.3f}) "
          f"wall={time.time()-t0:.1f}s", flush=True)
    return umax_hist

print("=== consistent operator (L = -div(grad)) ===", flush=True)
short_run_consistent(0.1, 20, label="consistent_dx0.1")
