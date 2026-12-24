#!/usr/bin/env python3
"""ISPH (projection) solver for the 2-D lid-driven cavity (closed box).

This is a *case-level* adaptation of the repository's verified ISPH projection
machinery (``tensorsph.isph_channel``, Cummins & Rudman 1999 / Shao & Lo 2003)
to a closed square box: the four walls are static particle bands on the same
lattice as the fluid, the top band carries the lid velocity ``(U_lid, 0)``, and
the pressure Poisson problem is pure-Neumann on all four walls (the
``_solve_pinned`` constant-mode fix of the channel solver is reused).

The point of using the projection solver instead of the production WCSPH
(``tensorsph.droplet_impact``) is measurable: WCSPH obtains the pressure from a
Tait equation of state on a *summation* density, and the summation smoothing
acts as numerical diffusion that smears the Re=400 near-wall boundary layers
(measured on the R1 cavity: u_min on the vertical centreline is -0.033 vs the
Ghia-1982 -0.327 at 48x48, i.e. the primary vortex is ~10x too weak).  The
projection solver has no Tait EOS and no acoustic Courant limit; its time step
is set by the convective CFL and the viscous limit only, and the pressure is
the solution of a Poisson equation that makes the corrected velocity field
discretely divergence free.

Operators are the pairwise SPH sums of the channel solver (divergence,
gradient, Laplacian, viscous Laplacian), each normalised by its own kernel
moment so that they are first-order consistent on a disordered cloud.  The
wall enters the viscous operator (that is what makes the no-slip condition a
force and not a clamp) and the summation density, and is excluded from the
pressure unknowns with a zero-normal-gradient treatment.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .droplet_impact import (
    cubic_spline_kernel,
    lattice_kernel_sum,
    pair_kernels,
    resolve_device,
)
from .isph_channel import (
    divergence,
    pressure_gradient,
    viscous_laplacian,
)

__all__ = [
    "CavityConfig",
    "build_cavity",
    "pair_geometry",
    "summation_density",
    "poisson_cavity",
    "project",
    "run_case",
    "main",
]


@dataclasses.dataclass
class CavityConfig:
    """Non-dimensional-free description of the lid-driven cavity."""

    L: float = 1.0
    resolution: int = 48          # particles per side
    h_factor: float = 1.3
    rho0: float = 1000.0
    viscosity: float = 0.0025     # Re = U_lid L / nu = 400
    U_lid: float = 1.0
    wall_layers: int = 3
    cfl: float = 0.05             # small CFL keeps the lattice regular
    viscous_safety: float = 0.125
    t_end: float = 20.0
    t_average: float = 0.5
    xsph: float = 0.00
    remesh_interval: int = 8  # remesh every N steps
    laplacian_eta: float = 0.1    # 0.1 * h (isph_periodic convention)
    steps_max: int = 200_000

    @property
    def dx(self) -> float:
        return self.L / self.resolution

    @property
    def h(self) -> float:
        return self.h_factor * self.dx


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def build_cavity(cfg: CavityConfig, device) -> dict:
    """Fluid lattice on ``[0, L]^2`` plus static wall bands on all four faces.

    The fluid is at ``x = dx/2 + k dx``, ``y = dx/2 + k dx`` (half-cell offset).
    Each wall face carries ``wall_layers`` bands one lattice spacing apart,
    starting half a spacing outside the face.  The top band is the moving lid:
    its ``vel`` is ``(U_lid, 0)``, the other three faces are at rest.
    """
    dx = cfg.dx
    xs = torch.arange(dx * 0.5, cfg.L, dx, device=device)
    ys = torch.arange(dx * 0.5, cfg.L, dx, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    fluid = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    n_fluid = fluid.shape[0]

    walls = []
    for layer in range(cfg.wall_layers):
        # bottom band (y < 0)
        yb = torch.full_like(xs, -dx * 0.5 - layer * dx)
        walls.append(torch.stack((xs, yb), dim=-1))
        # top band (y > L) -- the moving lid
        yt = torch.full_like(xs, cfg.L + dx * 0.5 + layer * dx)
        walls.append(torch.stack((xs, yt), dim=-1))
        # left band (x < 0)
        xl = torch.full_like(ys, -dx * 0.5 - layer * dx)
        walls.append(torch.stack((xl, ys), dim=-1))
        # right band (x > L)
        xr = torch.full_like(ys, cfg.L + dx * 0.5 + layer * dx)
        walls.append(torch.stack((xr, ys), dim=-1))
    wall = torch.cat(walls, dim=0)
    n_wall = wall.shape[0]

    pos = torch.cat((fluid, wall), dim=0)
    # Lattice-calibrated mass: m = rho0 / S removes the discrete kernel-sum
    # offset so that the summation density of a perfect lattice is rho0.
    mass_unit = cfg.rho0 / lattice_kernel_sum(cfg.h, dx)
    mass = torch.full((pos.shape[0],), mass_unit, device=device)
    vel = torch.zeros_like(pos)
    vel[n_fluid:, 0] = cfg.U_lid * (wall[:, 1] > cfg.L).to(pos.dtype)
    kind = torch.zeros(pos.shape[0], dtype=torch.long, device=device)
    kind[n_fluid:] = 1
    return {
        "pos": pos,
        "mass": mass,
        "vel": vel,
        "n_fluid": n_fluid,
        "n_wall": n_wall,
        "kind": kind,
        "walls0": wall.clone(),
    }


def pair_geometry(pos: torch.Tensor, h: float) -> dict:
    """All unordered pairs inside ``2h`` (no periodicity: a closed box)."""
    n = pos.shape[0]
    delta = pos[:, None, :] - pos[None, :, :]
    r = torch.linalg.vector_norm(delta, dim=-1)
    inside = (r < 2.0 * h) & (r > 1e-12)
    inside = torch.triu(inside, diagonal=1)
    ii, jj = torch.nonzero(inside, as_tuple=True)
    d = delta[ii, jj]
    rr = r[ii, jj]
    w, g = pair_kernels(d, h)
    return {"ii": ii, "jj": jj, "r": rr, "w": w, "g": g, "delta": d, "n": n}


# --------------------------------------------------------------------------- #
# SPH operators (reused from the channel solver)
# --------------------------------------------------------------------------- #

def summation_density(geo: dict, mass: torch.Tensor, h: float) -> torch.Tensor:
    """``rho_i = sum_j m_j W_ij`` including the self term."""
    ii, jj, w = geo["ii"], geo["jj"], geo["w"]
    zero = torch.zeros(1, dtype=mass.dtype, device=mass.device)
    rho = mass * cubic_spline_kernel(zero, h).reshape(())
    rho = rho.index_add(0, ii, mass[jj] * w)
    rho = rho.index_add(0, jj, mass[ii] * w)
    return rho


def _lap_coeffs_cavity(geo: dict, volume: torch.Tensor, n_fluid: int,
                       eta: float) -> tuple:
    """Symmetric graph-Laplacian coefficients ``c_ij > 0`` over fluid-fluid pairs."""
    ii, jj, g, d, r = geo["ii"], geo["jj"], geo["g"], geo["delta"], geo["r"]
    fluid = (ii < n_fluid) & (jj < n_fluid)
    i = ii[fluid]
    j = jj[fluid]
    rdot = (g[fluid] * d[fluid]).sum(dim=1)
    coef = -2.0 * (0.5 * (volume[i] + volume[j])) * rdot / (r[fluid] ** 2 + eta ** 2)
    n = n_fluid
    diag = torch.zeros(n, dtype=volume.dtype, device=volume.device)
    diag = diag.index_add(0, i, coef).index_add(0, j, coef)
    return i, j, coef, diag.clamp_min(1e-30)


def poisson_cavity(geo: dict, source: torch.Tensor, volume: torch.Tensor,
                   n_fluid: int, eta: float, rel_tol: float = 1e-6,
                   max_iter: int = 2000) -> tuple:
    """Jacobi-preconditioned CG for ``L p = source`` (``L`` = :func:`laplacian`)."""
    i, j, coef, a = _lap_coeffs_cavity(geo, volume, n_fluid, eta)

    def apply(q):
        q = q - q.mean()
        val = coef * (q[i] - q[j])
        out = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
        out = out.index_add(0, i, val).index_add(0, j, -val)
        return out - out.mean()

    b = source - source.mean()
    p = torch.zeros_like(b)
    norm0 = torch.linalg.vector_norm(b).clamp_min(1e-300)
    if float(norm0) < 1e-12:
        return p, 0
    r = b.clone()
    z = r / a
    d = z.clone()
    rz = (r * z).sum()
    it = 0
    for it in range(1, max_iter + 1):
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
    return p - p.mean(), it


def project(cloud: dict, geo: dict, cfg: CavityConfig, dt: float,
            rho: torch.Tensor, n_fluid: int) -> dict:
    """One pressure projection: solve the Poisson equation and correct ``u``."""
    pos, vel, mass = cloud["pos"], cloud["vel"], cloud["mass"]
    volume = mass / rho
    eta = cfg.laplacian_eta * cfg.h

    div_star = divergence(geo, vel, volume, n_fluid=n_fluid)
    div_fluid = div_star[:n_fluid]
    # L ~ -grad^2 (see _lap_coeffs_cavity), so the Poisson is L p = -(rho0/dt) div u*.
    # The + sign would double the divergence every step (measured in R2).
    b = -(cfg.rho0 / dt) * div_fluid
    vf = volume[0:n_fluid]
    mean_b = float((vf * b).sum() / vf.sum())
    b = b - mean_b

    p, _it = poisson_cavity(geo, b, volume, n_fluid, eta)
    if not torch.all(torch.isfinite(p)):
        raise RuntimeError("Poisson CG returned non-finite pressure")
    pressure = torch.zeros(pos.shape[0], dtype=pos.dtype, device=pos.device)
    pressure[0:n_fluid] = p

    grad = pressure_gradient(geo, pressure, volume, n_fluid)
    vel = vel - (dt / cfg.rho0) * grad
    vel[n_fluid:] = cloud["vel"][n_fluid:]

    div_after = divergence(geo, vel, volume, n_fluid=n_fluid)[0:n_fluid]
    cloud["vel"] = vel
    return {
        "pressure": pressure,
        "div_before": float(torch.sqrt(torch.mean(div_fluid ** 2))),
        "div_after": float(torch.sqrt(torch.mean(div_after ** 2))),
        "mean_divergence_before": float((vf * div_fluid).sum() / vf.sum()),
        "divergence_reduction": (
            float(torch.sqrt(torch.mean(div_after ** 2))) /
            float(torch.sqrt(torch.mean(div_fluid ** 2)))
            if float(torch.sqrt(torch.mean(div_fluid ** 2))) > 1e-12 else float("nan")
        ),
    }



def _xsph(geo: dict, vel: torch.Tensor, volume: torch.Tensor, h: float,
          eps: float, n_fluid: int) -> torch.Tensor:
    """Beltrami-style velocity smoothing, acting on fluid particles only."""
    ii, jj, w = geo["ii"], geo["jj"], geo["w"]
    fluid = (ii < n_fluid) & (jj < n_fluid)
    i, j, ww = ii[fluid], jj[fluid], w[fluid]
    denom = torch.zeros(n_fluid, dtype=vel.dtype, device=vel.device)
    denom = denom.index_add(0, i, volume[j] * ww)
    denom = denom.index_add(0, j, volume[i] * ww)
    num = torch.zeros((n_fluid, 2), dtype=vel.dtype, device=vel.device)
    num = num.index_add(0, i, (volume[j] * ww).unsqueeze(-1) * (vel[j] - vel[i]))
    num = num.index_add(0, j, (volume[i] * ww).unsqueeze(-1) * (vel[i] - vel[j]))
    out = vel.clone()
    out[:n_fluid] = vel[:n_fluid] + eps * num / denom.clamp_min(1e-30).unsqueeze(-1)
    return out

# --------------------------------------------------------------------------- #
# Time stepping
# --------------------------------------------------------------------------- #

def _stability_dt(cfg: CavityConfig, u_max: float) -> float:
    """Convective CFL and viscous limit (no acoustic limit in ISPH)."""
    dt_cfl = cfg.cfl * cfg.h / max(cfg.U_lid, u_max, 1e-12)
    dt_visc = cfg.viscous_safety * cfg.h ** 2 / cfg.viscosity
    return min(dt_cfl, dt_visc)



def remesh_lattice(pos: torch.Tensor, vel: torch.Tensor, mass: torch.Tensor,
                   n_fluid: int, cfg: CavityConfig) -> tuple:
    """Remesh fluid particles to a regular lattice, interpolating velocity and mass.
    
    This prevents particle clustering that occurs with Euler advection in closed
    domains with strong vortices. The wall particles are left unchanged.
    """
    dx = cfg.dx
    xs = torch.arange(dx * 0.5, cfg.L, dx, device=pos.device)
    ys = torch.arange(dx * 0.5, cfg.L, dx, device=pos.device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    new_pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    
    # Interpolate velocity to new positions using linear interpolation
    # For each new position, find the 4 nearest fluid particles and interpolate
    old_pos = pos[:n_fluid]
    old_vel = vel[:n_fluid]
    
    # Compute distances from new positions to old positions
    delta = new_pos[:, None, :] - old_pos[None, :, :]
    r = torch.linalg.vector_norm(delta, dim=-1)
    
    # Find the 4 nearest neighbors for each new position
    k = min(4, n_fluid)
    _, idx = torch.topk(r, k, dim=1, largest=False)
    
    # Get distances and velocities of neighbors
    r_neighbors = torch.gather(r, 1, idx)
    # idx has shape (n_fluid, k), gather from old_vel which has shape (n_fluid, 2)
    # Use advanced indexing: old_vel[idx] has shape (n_fluid, k, 2)
    vel_neighbors = old_vel[idx]
    
    # Inverse-distance weighting (with regularization)
    w = 1.0 / (r_neighbors ** 2 + 1e-10)
    w = w / w.sum(dim=1, keepdim=True)
    
    new_vel = (w.unsqueeze(-1) * vel_neighbors).sum(dim=1)
    
    # Mass is conserved (same number of particles, same mass per particle)
    new_mass = mass[:n_fluid].clone()
    
    # Update positions and velocities (fluid particles only)
    pos[:n_fluid] = new_pos
    vel[:n_fluid] = new_vel
    mass[:n_fluid] = new_mass
    
    return pos, vel, mass


def run_case(cfg: CavityConfig, device, report: bool = False) -> dict:
    """Integrate the ISPH cavity to steady state and return the sampled field."""
    cloud = build_cavity(cfg, device)
    pos, vel, mass = cloud["pos"], cloud["vel"], cloud["mass"]
    n_fluid = cloud["n_fluid"]
    walls0 = cloud["walls0"]
    h = cfg.h
    eta = cfg.laplacian_eta * cfg.h

    t = 0.0
    steps = 0
    t_start = time.time()
    trace = []
    vc_sum = torch.zeros(cfg.resolution, dtype=pos.dtype, device=device)
    vc_cnt = torch.zeros(cfg.resolution, dtype=pos.dtype, device=device)
    hc_sum = torch.zeros(cfg.resolution, dtype=pos.dtype, device=device)
    hc_cnt = torch.zeros(cfg.resolution, dtype=pos.dtype, device=device)
    samples = 0
    last_div = {"div_before": 0.0, "div_after": 0.0}
    t_average_from = cfg.t_end - cfg.t_average

    while t < cfg.t_end and steps < cfg.steps_max:
        # Remesh periodically to prevent particle clustering (before viscosity/projection)
        if steps > 0 and steps % max(1, cfg.remesh_interval) == 0:
            pos, vel, mass = remesh_lattice(pos, vel, mass, n_fluid, cfg)

        geo = pair_geometry(pos, h)
        rho = summation_density(geo, mass, h)
        volume = mass / rho
        u_max = float(torch.linalg.vector_norm(vel[0:n_fluid], dim=-1).max()) if n_fluid else 0.0
        dt = _stability_dt(cfg, u_max)
        dt = min(dt, cfg.t_end - t) if cfg.t_end - t > 1e-12 else dt

        # 1. prediction: viscosity (walls carry the lid velocity -> no-slip)
        lap = viscous_laplacian(geo, vel, volume, eta)
        lap_full = torch.zeros_like(vel)
        lap_full[0:n_fluid] = lap[0:n_fluid]
        vel = vel + dt * cfg.viscosity * lap_full
        vel[n_fluid:] = cloud["vel"][n_fluid:]

        # 2. projection
        cloud["vel"] = vel
        try:
            proj = project(cloud, geo, cfg, dt, rho, n_fluid)
        except Exception as e:
            print("  FAIL at step=%d t=%.4f dt=%.5f u_max=%.4f: %s"
                  % (steps, t, dt, u_max, e))
            raise
        vel = cloud["vel"]
        last_div = proj

        # 3. advection
        pos = pos + dt * vel
        pos[n_fluid:] = walls0

        # Clamp particles to stay within the cavity (prevent escape through walls)
        below = pos[0:n_fluid, 1] < 0.5 * cfg.dx
        above = pos[0:n_fluid, 1] > cfg.L - 0.5 * cfg.dx
        left = pos[0:n_fluid, 0] < 0.5 * cfg.dx
        right = pos[0:n_fluid, 0] > cfg.L - 0.5 * cfg.dx
        if bool((below | above | left | right).any()):
            pos[0:n_fluid, 1] = torch.clamp(pos[0:n_fluid, 1], 0.5 * cfg.dx,
                                            cfg.L - 0.5 * cfg.dx)
            pos[0:n_fluid, 0] = torch.clamp(pos[0:n_fluid, 0], 0.5 * cfg.dx,
                                            cfg.L - 0.5 * cfg.dx)

        # xsph stabilization (Beltrami-style velocity smoothing)
        if cfg.xsph > 0.0:
            geo = pair_geometry(pos, h)
            rho = summation_density(geo, mass, h)
            volume = mass / rho
            vel = _xsph(geo, vel, volume, h, cfg.xsph, n_fluid)
            vel[n_fluid:] = cloud["vel"][n_fluid:]

        t += dt
        steps += 1

        if t >= t_average_from:
            vx = pos[0:n_fluid, 0]
            vy = pos[0:n_fluid, 1]
            vsel = torch.abs(vx - 0.5 * cfg.L) < 0.5 * cfg.dx
            if bool(vsel.any()):
                rows = torch.clamp((vy[vsel] / cfg.dx).long(), 0, cfg.resolution - 1)
                vc_sum = vc_sum.index_add(0, rows, vel[0:n_fluid][vsel, 0])
                vc_cnt = vc_cnt.index_add(0, rows, torch.ones_like(rows, dtype=vc_cnt.dtype))
            hsel = torch.abs(vy - 0.5 * cfg.L) < 0.5 * cfg.dx
            if bool(hsel.any()):
                rows = torch.clamp((vx[hsel] / cfg.dx).long(), 0, cfg.resolution - 1)
                hc_sum = hc_sum.index_add(0, rows, vel[0:n_fluid][hsel, 1])
                hc_cnt = hc_cnt.index_add(0, rows, torch.ones_like(rows, dtype=hc_cnt.dtype))
            samples += 1

        if steps <= 10 or steps % max(1, int(round(cfg.t_end / (cfg.t_average or 1.0) / 50.0))) == 0:
            ke = 0.5 * (vel[0:n_fluid] * vel[0:n_fluid]).sum().item() / n_fluid
            trace.append({
                "t": t,
                "steps": steps,
                "dt": dt,
                "u_max": u_max,
                "ke": ke,
                "div_rms_before": proj["div_before"],
                "div_rms_after": proj["div_after"],
            })

    wall_clock = time.time() - t_start

    vc = []
    for k in range(cfg.resolution):
        if float(vc_cnt[k]) == 0.0:
            continue
        vc.append({
            "coord": (k + 0.5) * cfg.dx,
            "coord_over_L": (k + 0.5) * cfg.dx / cfg.L,
            "value": float(vc_sum[k] / vc_cnt[k]),
            "count": int(vc_cnt.get(k, 0)) if isinstance(vc_cnt, dict) else int(vc_cnt[k]),
        })
    hc = []
    for k in range(cfg.resolution):
        if float(hc_cnt[k]) == 0.0:
            continue
        hc.append({
            "coord": (k + 0.5) * cfg.dx,
            "coord_over_L": (k + 0.5) * cfg.dx / cfg.L,
            "value": float(hc_sum[k] / hc_cnt[k]),
            "count": int(hc_cnt.get(k, 0)) if isinstance(hc_cnt, dict) else int(hc_cnt[k]),
        })

    return {
        "case": "isph_lid_driven_cavity",
        "resolution": cfg.resolution,
        "dx": cfg.dx,
        "h": cfg.h,
        "L": cfg.L,
        "viscosity": cfg.viscosity,
        "U_lid": cfg.U_lid,
        "rho0": cfg.rho0,
        "t_end": cfg.t_end,
        "t_reached": t,
        "steps": steps,
        "n_fluid": n_fluid,
        "n_wall": cloud["n_wall"],
        "n_averaged_samples": samples,
        "samples": samples,
        "wall_clock_s": wall_clock,
        "vertical_centreline": vc,
        "horizontal_centreline": hc,
        "trace": trace,
        "divergence_rms_before": last_div["div_before"],
        "divergence_rms_after": last_div["div_after"],
        "divergence_reduction": (
            last_div["div_after"] / last_div["div_before"]
            if last_div["div_before"] else float("nan")
        ),
    }


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=48)
    parser.add_argument("--re", type=float, default=400.0)
    parser.add_argument("--t-end", type=float, default=20.0)
    parser.add_argument("--out", default="runs/isph_cavity")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--xsph", type=float, default=0.0)
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    device = resolve_device("cpu")
    cfg = CavityConfig(
        L=1.0,
        resolution=args.grid,
        viscosity=1.0 * 1.0 / args.re,
        U_lid=1.0,
        t_end=args.t_end,
        xsph=args.xsph,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = run_case(cfg, device)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("ISPH cavity: grid=%d Re=%g t_end=%g steps=%d wall_clock=%.1fs"
          % (args.grid, args.re, args.t_end, result["steps"], result["wall_clock_s"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
