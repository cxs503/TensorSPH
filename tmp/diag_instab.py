#!/usr/bin/env python3
"""Fast instability probe: smaller grid, fewer steps."""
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

def short_run(dx, n_steps, courant=0.05, h_factor=1.2, shifting=0.3,
              rel_tol=1e-6, max_iter=2000, label=""):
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
        p = R.poisson_3d(pos, source, vol, pairs, h, box, rel_tol=rel_tol, max_iter=max_iter)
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

print("=== baseline (current code) ===", flush=True)
short_run(0.1, 20, label="baseline_dx0.1")
print("=== tighter CG ===", flush=True)
short_run(0.1, 20, rel_tol=1e-10, max_iter=20000, label="cg_tight_dx0.1")
print("=== smaller courant ===", flush=True)
short_run(0.1, 20, courant=0.01, label="courant0.01_dx0.1")
print("=== no shifting ===", flush=True)
short_run(0.1, 20, shifting=0.0, label="no_shift_dx0.1")
