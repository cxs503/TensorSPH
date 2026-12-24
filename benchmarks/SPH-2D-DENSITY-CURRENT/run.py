"""Benchmark runner for SPH-2D-DENSITY-CURRENT.

2-D lock-exchange gravity current: front speed vs the Benjamin (1968) closed
form

    U = sqrt( g' h (H-h) / (H+h) ),   g' = g (rho1-rho2) / rho1 ,

and the front Froude number Fr = U / sqrt(g' h).

Geometry (classical lock-exchange, closed channel):
    * channel [0, L] x [0, H];
    * a gate at x = L/2;
    * heavy fluid (rho1) fills the bottom-left: x < L/2, y < h;
    * light fluid (rho2) fills everything else;
    * the system starts at rest; on release the heavy fluid propagates to the
      right under the light fluid and the light fluid returns on top.

Solver: the WCSPH core of ``tensorsph.droplet_impact`` (``rhs`` + static wall
lattice + symplectic-Euler loop, the same integrator as
``tensorsph.dam_break.run_case``).  The two fluids are represented by
per-particle masses and, crucially, a *per-particle reference density*
(``rho0_field``) handed to the Tait equation of state: each particle is
measured against its own rest density, so the light fluid (rho2 < rho1) is not
clamped to zero pressure by the heavy fluid's reference and can push back.
That return pressure is what turns a dam-break-like outflow into the
lock-exchange and is the physical content of the fix.

Particle masses are calibrated (``rho0_i / S`` with ``S`` the discrete lattice
kernel sum) so the interior of each fluid starts at exactly its rest density
with zero spurious startup pressure.

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-2D-DENSITY-CURRENT/run.py \
        --resolutions 8 12 16 --t-end 3.0 \
        --json-out benchmarks/SPH-2D-DENSITY-CURRENT/out/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorsph.droplet_impact import (  # noqa: E402
    Config,
    apply_boundary,
    cell_centres,
    lattice_kernel_sum,
    resolve_device,
    rhs,
    wall_lattice,
)
from tensorsph.neighbor_search import PairListCache  # noqa: E402


# --------------------------------------------------------------------------- #
# References (Benjamin 1968)
# --------------------------------------------------------------------------- #
def benjamin_g_prime(g: float, rho1: float, rho2: float) -> float:
    return g * (rho1 - rho2) / rho1


def benjamin_front_speed(g: float, rho1: float, rho2: float,
                         h: float, H: float) -> float:
    gp = benjamin_g_prime(g, rho1, rho2)
    return math.sqrt(gp * h * (H - h) / (H + h))


def benjamin_froude(U: float, gp: float, h: float) -> float:
    return U / math.sqrt(gp * h)


# --------------------------------------------------------------------------- #
# Initial state
# --------------------------------------------------------------------------- #
def make_two_fluid(cfg: Config, L: float, H: float, h: float,
                   rho1: float, rho2: float, dev: torch.device):
    """Lattice of the closed channel, heavy bottom-left, light elsewhere.

    Returns positions, per-particle mass, velocity, the heavy mask and the
    per-particle reference density (the two-fluid Tait reference).
    """
    dx = cfg.dx
    h_kern = cfg.h_factor * dx
    S = lattice_kernel_sum(h_kern, dx)
    xs = cell_centres(L, dx, dev)
    ys = cell_centres(H, dx, dev)
    XX, YY = torch.meshgrid(xs, ys, indexing="ij")
    positions = torch.stack((XX.reshape(-1), YY.reshape(-1)), dim=1)
    is_heavy = (positions[:, 0] < 0.5 * L) & (positions[:, 1] < h)
    rho0_field = torch.where(
        is_heavy,
        torch.full((), rho1, device=dev, dtype=positions.dtype),
        torch.full((), rho2, device=dev, dtype=positions.dtype))
    # Calibrated mass: the interior of each fluid starts at exactly rho0_i.
    mass = (rho0_field / S).to(positions.dtype)
    velocity = torch.zeros_like(positions)
    return positions, mass, velocity, is_heavy, rho0_field


def make_wall(cfg: Config, dev: torch.device, L: float, H: float, h: float,
              rho1: float, rho2: float):
    """Closed-channel wall (bottom + sides + top) with a per-site mass.

    The core ``wall_lattice`` builds the bottom and the two side walls; the
    lock-exchange channel is closed at the top, so a mirrored top wall is
    appended (same layering and corner overhang as the bottom wall).

    Each wall site is given the calibrated mass of the fluid it touches in the
    initial configuration (heavy below ``y = h`` on the left / below the gate,
    light elsewhere). A single uniform wall mass would inflate or deflate the
    neighbouring summation density of one of the two fluids and the Tait law
    would turn that offset into a spurious pressure.
    """
    dx, layers = cfg.dx, cfg.wall_layers
    S = lattice_kernel_sum(cfg.h_factor * dx, dx)
    m_heavy = rho1 / S
    m_light = rho2 / S
    wall = wall_lattice(cfg, dev, top=H)
    span_x = torch.arange(-(layers - 0.5) * dx,
                          L + (layers - 0.5) * dx, dx, device=dev)
    parts = [wall]
    for layer in range(1, layers + 1):
        y = H - dx * 0.5 + layer * dx
        gx, gy = torch.meshgrid(span_x, torch.full_like(span_x[:1], y),
                                indexing="xy")
        parts.append(torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1))
    wall = torch.cat(parts, dim=0)
    wx, wy = wall[:, 0], wall[:, 1]
    mass_field = torch.empty(wall.shape[0], device=dev, dtype=wall.dtype)
    bottom = wy < 0.0
    mass_field[bottom] = torch.where(wx[bottom] < 0.5 * L,
                                     m_heavy, m_light)
    top = (wy > H) & ~bottom
    mass_field[top] = m_light
    left = (wx < 0.0) & ~bottom & ~top
    mass_field[left] = torch.where(wy[left] < h, m_heavy, m_light)
    right = (wx > L) & ~bottom & ~top & ~left
    mass_field[right] = m_light
    return wall, mass_field


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def front_x_heavy(positions: torch.Tensor, is_heavy: torch.Tensor,
                  percentile: float = 99.0) -> float:
    """Robust leading-edge x of the heavy fluid (high percentile)."""
    if not bool(is_heavy.any()):
        return 0.0
    hx = positions[is_heavy, 0]
    n = hx.numel()
    if n == 1:
        return float(hx.max())
    k = max(1, min(n, int(math.ceil(percentile / 100.0 * n))))
    return float(torch.kthvalue(hx, k).values)


def rear_x_heavy(positions: torch.Tensor, is_heavy: torch.Tensor,
                 percentile: float = 1.0) -> float:
    """Trailing edge of the heavy fluid (low percentile)."""
    if not bool(is_heavy.any()):
        return 0.0
    hx = positions[is_heavy, 0]
    n = hx.numel()
    if n == 1:
        return float(hx.min())
    k = max(1, min(n, int(math.ceil(percentile / 100.0 * n))))
    return float(torch.kthvalue(hx, k).values)


def linear_slope(t: list[float], x: list[float]) -> tuple[float, float]:
    """Least-squares slope and R^2 of x(t)."""
    n = len(t)
    if n < 4:
        return 0.0, 0.0
    tt = torch.tensor(t, dtype=torch.float64)
    xx = torch.tensor(x, dtype=torch.float64)
    tm, xm = tt.mean(), xx.mean()
    denom = ((tt - tm) ** 2).sum()
    if denom <= 0:
        return 0.0, 0.0
    slope = float(((tt - tm) * (xx - xm)).sum() / denom)
    resid = xx - (xm + slope * (tt - tm))
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((xx - xm) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def window_speed(times: list[float], fronts: list[float],
                 t0: float, t1: float) -> tuple[float, float]:
    """Slope + R^2 of x_f(t) restricted to the window [t0, t1]."""
    sel_t, sel_x = [], []
    for tt, xx in zip(times, fronts):
        if t0 <= tt <= t1:
            sel_t.append(tt)
            sel_x.append(xx)
    if len(sel_t) < 4:
        return float("nan"), float("nan")
    return linear_slope(sel_t, sel_x)


# --------------------------------------------------------------------------- #
# One resolution
# --------------------------------------------------------------------------- #
def run_one(resolution: int, t_end: float, L: float, H: float, h: float,
            rho1: float, rho2: float, g: float, c0: float, gamma: float,
            device: str, record: bool = True) -> dict:
    dx = H / resolution
    cfg = Config(
        dx=dx,
        h_factor=1.3,
        rho0=rho1,
        sound_speed=c0,
        gamma=gamma,
        gravity=g,
        viscosity=0.0,
        device=device,
        pool_width=L,
        pool_depth=H,
        max_courant=0.9,
        boundary="wall",
        wall_layers=3,
        pair_skin_factor=0.25,
    )
    h_kern = cfg.h_factor * dx
    dt = cfg.max_courant * h_kern / cfg.sound_speed
    steps = int(round(t_end / dt))
    output_every = max(1, int(round(0.02 / dt)))

    dev = resolve_device(device)
    positions, mass, velocity, is_heavy, rho0_field = make_two_fluid(
        cfg, L, H, h, rho1, rho2, dev)
    wall, wall_mass_field = make_wall(cfg, dev, L, H, h, rho1, rho2)
    fluid_count = positions.shape[0]
    cache = PairListCache(2.0 * h_kern, cfg.pair_skin_factor * h_kern,
                          fluid_count=fluid_count)
    all_positions = torch.cat((positions, wall), dim=0)

    gate_x = 0.5 * L
    times: list[float] = []
    fronts: list[float] = []
    rears: list[float] = []
    elapsed = 0.0
    t0 = time.perf_counter()
    max_speed = 0.0
    for step in range(steps + 1):
        all_positions[:fluid_count] = positions
        pairs, _ = cache.get(all_positions)
        density, pressure, acc = rhs(positions, velocity, mass, cfg,
                                     pairs=pairs, wall=wall, dt=dt,
                                     rho0_field=rho0_field,
                                     wall_mass_field=wall_mass_field)
        if not torch.isfinite(acc).all():
            raise FloatingPointError(f"non-finite acceleration at step {step}")
        speed = float(torch.linalg.vector_norm(velocity, dim=-1).max())
        max_speed = max(max_speed, speed)
        if step % output_every == 0 or step == steps:
            times.append(elapsed)
            fronts.append(front_x_heavy(positions, is_heavy))
            rears.append(rear_x_heavy(positions, is_heavy))
        if step == steps:
            break
        velocity = velocity + dt * acc
        positions = positions + dt * velocity
        apply_boundary(positions, velocity, cfg, top=H)
        elapsed += dt
    wall_time = time.perf_counter() - t0

    # Head speed in the initial (lock-release) phase: the steady regime after
    # the short startup transient. The front reaches its steady (Benjamin)
    # speed by ~t = 0.2 s, so the fixed window [0.2, 0.6] s sits in the steady
    # regime (and well before lock depletion). A fixed window is used (rather
    # than a most-linear scan) so the measurement is reproducible at the short
    # t_end the cluster budget allows.
    t0w, t1w = 0.2, 0.6
    U_fit, r2_fit = window_speed(times, fronts, t0w, t1w)
    U_avg = (fronts[-1] - gate_x) / max(times[-1] - times[0], 1.0e-12)
    out = {
        "resolution_H_over_dx": resolution,
        "dx": dx,
        "n_particles": int(fluid_count),
        "n_heavy": int(is_heavy.sum()),
        "steps": int(steps),
        "dt": dt,
        "wall_time_s": wall_time,
        "max_speed": max_speed,
        "front_speed_fit": U_fit,
        "front_speed_fit_r2": r2_fit,
        "front_speed_window": [t0w, t1w],
        "front_speed_avg": U_avg,
    }
    if record:
        out["front_times"] = times
        out["front_positions"] = fronts
        out["rear_positions"] = rears
        out["final_positions"] = positions.detach().cpu()
        out["is_heavy"] = is_heavy.detach().cpu()
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resolutions", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--t-end", type=float, default=3.0)
    ap.add_argument("--L", type=float, default=2.5, help="channel length (m)")
    ap.add_argument("--H", type=float, default=0.1)
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--rho1", type=float, default=1000.0)
    ap.add_argument("--rho2", type=float, default=500.0)
    ap.add_argument("--g", type=float, default=9.81)
    ap.add_argument("--c0", type=float, default=20.0)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--json-out", type=str,
                    default=os.path.join(os.path.dirname(__file__),
                                         "out", "results.json"))
    args = ap.parse_args()

    U_ref = benjamin_front_speed(args.g, args.rho1, args.rho2, args.h, args.H)
    gp = benjamin_g_prime(args.g, args.rho1, args.rho2)
    Fr_ref = benjamin_froude(U_ref, gp, args.h)
    print(f"Benjamin (1968): U_ref = {U_ref:.5f} m/s, g' = {gp:.4f} m/s2, "
          f"Fr_ref = {Fr_ref:.5f}", flush=True)

    results = []
    for res in args.resolutions:
        print(f"\n=== resolution H/dx = {res} ===", flush=True)
        r = run_one(res, args.t_end, args.L, args.H, args.h, args.rho1,
                    args.rho2, args.g, args.c0, args.gamma, args.device)
        U = r["front_speed_fit"]
        Fr = benjamin_froude(U, gp, args.h)
        rel = abs(U - U_ref) / abs(U_ref)
        r["U_measured"] = U
        r["Fr_measured"] = Fr
        r["rel_error_U"] = rel
        print(f"  n={r['n_particles']} heavy={r['n_heavy']} "
              f"steps={r['steps']} dt={r['dt']:.2e} "
              f"wall={r['wall_time_s']:.1f}s", flush=True)
        print(f"  U_fit = {U:.5f} m/s (window {r['front_speed_window']}, "
              f"R2={r['front_speed_fit_r2']:.4f}; avg {r['front_speed_avg']:.5f}), "
              f"Fr = {Fr:.5f}, rel_err(U) = {rel:.3f}", flush=True)
        results.append(r)

    # Verdict on every resolution (the benchmark tolerance applies to the
    # measured front speed at each resolution of the ladder).
    pass_ = all(abs(r["U_measured"] - U_ref) / abs(U_ref) <= 0.10
                for r in results)

    out = {
        "case": "SPH-2D-DENSITY-CURRENT",
        "params": {
            "H": args.H, "g": args.g, "h": args.h, "c0": args.c0,
            "rho1": args.rho1, "rho2": args.rho2, "gamma": args.gamma,
            "t_end": args.t_end, "L": args.L,
            "resolutions_H_over_dx": args.resolutions,
        },
        "ref": {
            "front_speed_U": U_ref,
            "front_froude_number_Fr": Fr_ref,
            "g_prime": gp,
            "source": "Benjamin (1968) JFM 31:209-248",
        },
        "results": [
            {k: v for k, v in r.items()
             if k not in ("final_positions", "is_heavy")}
            for r in results
        ],
        "verdict": "PASS" if pass_ else "FAIL",
    }
    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nVerdict: {out['verdict']}  (results -> {args.json_out})",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
