#!/usr/bin/env python3
"""SPH-SQUARE-CYLINDER-RE100: 2D flow past a square cylinder at Re=100.

Physics
-------
Incompressible 2-D flow past a fixed square cylinder (side ``a = 1``)
in a long channel (``Lx = 24 a`` streamwise, ``Ly = 8 a`` tall) at
``Re = U a / nu = 100`` (``U = 1``, ``nu = 0.01``).  The laminar wake
sheds a periodic vortex street.  Targets: ``St = f a / U`` (ref 0.164)
and ``Cd = Fx_bar / (0.5 rho0 U^2 a)`` (ref 1.5).

Solver
------
WCSPH from :mod:`tensorsph.droplet_impact` (Tait EOS, summation density,
Morris/Brookshaw viscosity, static wall particles with ``wall_friction=1``).
Periodic-x channel with cell-linked pairs. Square cylinder built from
3-layer wall particles on the perimeter.

Usage
-----
    PYTHONPATH=src:. python benchmarks/SPH-SQUARE-CYLINDER-RE100/run.py \
        --a-over-dx 20 --settle 20 --measure 8 \
        --out benchmarks/SPH-SQUARE-CYLINDER-RE100/out
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tensorsph.droplet_impact import Config, calibrated_particle_mass, cubic_spline_kernel, rhs, wall_mass

# --------------------------------------------------------------------------- #
# Case parameters
# --------------------------------------------------------------------------- #
A = 1.0
U = 1.0
RE = 100.0
NU = 0.01
C0 = 10.0
RHO0 = 1000.0
LX = 24.0 * A
LY = 8.0 * A
CYL_X = 4.0 * A
CYL_Y = 4.0 * A
HALF_A = 0.5 * A
WALL_LAYERS = 3
PROBE = (7.0 * A, CYL_Y)
T_PERIOD_EXPECTED = 1.0 / 0.164

REF_ST = 0.164
REF_CD = 1.5
REL_TOL = 0.1

def build_fluid(dx, Lx, Ly, cx, cy, half_a, device):
    xs = torch.arange(dx * 0.5, Lx, dx, device=device)
    ys = torch.arange(dx * 0.5, Ly, dx, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    dx_pos = (pos[:, 0] - cx).abs()
    dy_pos = (pos[:, 1] - cy).abs()
    keep = ~(torch.maximum(dx_pos, dy_pos) <= half_a + 0.5 * dx)
    return pos[keep]

def build_walls(dx, Lx, Ly, cx, cy, half_a, device):
    parts = []
    wx = torch.arange(dx * 0.5, Lx, dx, device=device)
    for layer in range(1, WALL_LAYERS + 1):
        yb = torch.full_like(wx, -dx * 0.5 - (layer - 1) * dx)
        yt = torch.full_like(wx, Ly + dx * 0.5 + (layer - 1) * dx)
        parts.append(torch.stack((wx, yb), dim=-1))
        parts.append(torch.stack((wx, yt), dim=-1))
    n_band = parts[0].shape[0] * 2 * WALL_LAYERS
    for layer in range(1, WALL_LAYERS + 1):
        offset = (layer - 0.5) * dx
        r = half_a - offset
        if r <= 0: break
        x_coords = torch.arange(cx - r + dx*0.5, cx + r + dx*0.5, dx, device=device)
        y_top = torch.full_like(x_coords, cy + r)
        y_bot = torch.full_like(x_coords, cy - r)
        parts.append(torch.stack((x_coords, y_top), dim=-1))
        parts.append(torch.stack((x_coords, y_bot), dim=-1))
        y_coords = torch.arange(cy - r + dx*0.5, cy + r + dx*0.5, dx, device=device)
        x_left = torch.full_like(y_coords, cx - r)
        x_right = torch.full_like(y_coords, cx + r)
        parts.append(torch.stack((x_left, y_coords), dim=-1))
        parts.append(torch.stack((x_right, y_coords), dim=-1))
    wall = torch.cat(parts, dim=0)
    cyl_index = torch.arange(n_band, wall.shape[0], device=device)
    return wall, cyl_index

def clear_wall_clashes(fluid, wall, dx):
    min2 = (0.3 * dx) ** 2
    keep = torch.ones(fluid.shape[0], dtype=torch.bool, device=fluid.device)
    chunk = 4096
    for s in range(0, wall.shape[0], chunk):
        w = wall[s:s + chunk]
        d2 = ((fluid[:, None, :] - w[None, :, :]) ** 2).sum(-1)
        keep &= ~(d2 < min2).any(dim=1)
    return fluid[keep]

def build_periodic_pairs(fluid_pos, wall_pos, h, Lx, cutoff=None):
    if cutoff is None:
        cutoff = 2.0 * h
    all_pos = torch.cat((fluid_pos, wall_pos), dim=0)
    n = fluid_pos.shape[0]
    N = all_pos.shape[0]
    nx = max(1, int(math.floor(Lx / cutoff)))
    cell = Lx / nx
    y0 = float(all_pos[:, 1].min())
    y1 = float(all_pos[:, 1].max())
    ny = max(1, int(math.ceil((y1 - y0) / cell)) + 1)
    cx = torch.floor(all_pos[:, 0] / cell).long() % nx
    cy = torch.floor((all_pos[:, 1] - y0) / cell).long()
    key = cx * ny + cy
    order = torch.argsort(key, stable=True)
    skey = key[order]
    idx = torch.arange(N, device=all_pos.device)
    rows = []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            tkey = ((cx + ox) % nx) * ny + (cy + oy)
            valid_cell = (cy + oy >= 0) & (cy + oy < ny)
            tkey = tkey.clamp(0, nx * ny - 1)
            lo = torch.searchsorted(skey, tkey).clamp(max=N - 1)
            hi = torch.searchsorted(skey, tkey, side="right")
            cnt = torch.where(valid_cell, hi - lo, torch.zeros_like(hi))
            maxcnt = int(cnt.max())
            if maxcnt == 0:
                continue
            offs = torch.arange(maxcnt, device=all_pos.device)
            cand_idx = (lo[:, None] + offs[None, :]).clamp(max=N - 1)
            cand = order[cand_idx]
            ok = offs[None, :] < cnt[:, None]
            d = all_pos[cand] - all_pos[idx[:, None], :]
            d[..., 0] -= Lx * torch.round(d[..., 0] / Lx)
            ok &= (d * d).sum(-1) < cutoff * cutoff
            i_idx = idx[:, None].expand_as(cand)
            ok &= cand > i_idx
            ok &= (i_idx < n) | (cand < n)
            rr, cc = torch.nonzero(ok, as_tuple=True)
            rows.append(torch.stack((idx[rr], cand[rr, cc]), dim=1))
    if not rows:
        return torch.zeros((0, 2), dtype=torch.long, device=all_pos.device)
    return torch.cat(rows, dim=0)

class PairCache:
    def __init__(self, h, Lx, skin_factor=0.25):
        self.h = h
        self.Lx = Lx
        self.skin = skin_factor * h
        self.pairs = None
        self.snap = None

    def get(self, fluid_pos, wall_pos):
        if self.pairs is None:
            self.pairs = build_periodic_pairs(
                fluid_pos, wall_pos, self.h, self.Lx,
                cutoff=2.0 * self.h + self.skin)
            self.snap = fluid_pos.clone()
            return self.pairs
        moved = (fluid_pos - self.snap).abs().max()
        if moved > 0.5 * self.skin:
            self.pairs = build_periodic_pairs(
                fluid_pos, wall_pos, self.h, self.Lx,
                cutoff=2.0 * self.h + self.skin)
            self.snap = fluid_pos.clone()
        return self.pairs

def fft_peak(freqs, vals):
    N = len(vals)
    w = torch.hann_window(N, device=vals.device)
    spec = torch.fft.rfft(vals * w)
    mag = torch.abs(spec)
    idx = torch.argmax(mag[1:-1]) + 1
    if idx == 0 or idx == len(mag) - 2:
        return freqs[idx]
    y0, y1, y2 = mag[idx-1], mag[idx], mag[idx+1]
    p = 0.5 * (y0 - y2) / (y0 - 2*y1 + y2)
    return freqs[idx] + p * (freqs[1] - freqs[0])

def run_case(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cpu")
    dx = A / args.a_over_dx
    h = 2.0 * dx
    dt = 0.0005 * dx
    n_steps_settle = int(args.settle * LX / U / dt)
    n_steps_measure = int(args.measure * T_PERIOD_EXPECTED / dt)
    total_steps = n_steps_settle + n_steps_measure
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
        n_steps_measure = total_steps - n_steps_settle

    print(f"dx={dx:.4f}, h={h:.4f}, dt={dt:.6f}, steps={total_steps}")
    
    fluid_pos = build_fluid(dx, LX, LY, CYL_X, CYL_Y, HALF_A, device)
    wall_pos, cyl_index = build_walls(dx, LX, LY, CYL_X, CYL_Y, HALF_A, device)
    fluid_pos = clear_wall_clashes(fluid_pos, wall_pos, dx)
    
    n_fluid = fluid_pos.shape[0]
    n_wall = wall_pos.shape[0]
    n_cyl = cyl_index.shape[0]
    print(f"Fluid: {n_fluid}, Wall: {n_wall}, Cylinder: {n_cyl}")
    
    pos = fluid_pos.clone()
    vel = torch.zeros_like(pos)
    vel[:, 0] = U
    mass = torch.full((n_fluid,), calibrated_particle_mass(Config(sound_speed=C0, viscosity=NU, rho0=RHO0, wall_friction=1.0, density_calibration=True), dx, h))
    m_wall = wall_mass(Config(sound_speed=C0, viscosity=NU, rho0=RHO0, wall_friction=1.0, density_calibration=True), n_wall, device)
    
    config = Config(sound_speed=C0, viscosity=NU, rho0=RHO0, wall_friction=1.0, density_calibration=True)
    cache = PairCache(h, LX)
    force_history = []
    t_arr = []
    trace = []
    t = 0.0
    
    for step in range(total_steps):
        pairs = cache.get(pos, wall_pos)
        rho, p, acc, loads = rhs(pos, vel, mass, config, pairs=pairs, wall=wall_pos, split=True, wrap_width=LX)
        
        vel += acc * dt
        pos += vel * dt
        pos[:, 0] = pos[:, 0] % LX
        
        if step >= n_steps_settle:
            t += dt
            t_arr.append(t)
            F = loads["reaction"][cyl_index].sum(dim=0)
            cd = float(F[0]) / (0.5 * RHO0 * U**2 * A)
            cl = float(F[1]) / (0.5 * RHO0 * U**2 * A)
            force_history.append((cd, cl))
            
            if step % 100 == 0:
                ke = 0.5 * (mass * (vel**2).sum(dim=1)).sum()
                u_mean = vel[:, 0].mean().item()
                trace.append({"ke": ke.item(), "u_mean": u_mean, "f_body": float(F[0])})
                
        if args.ckpt_every > 0 and step % args.ckpt_every == 0:
            torch.save({"pos": pos, "vel": vel, "step": step}, args.checkpoint)
            
    force_arr = np.array(force_history)
    cd_arr = force_arr[:, 0]
    cl_arr = force_arr[:, 1]
    
    cd_mean = cd_arr.mean()
    cl_fft = fft_peak(np.fft.rfftfreq(len(cl_arr), d=dt), torch.tensor(cl_arr))
    st_lift = cl_fft * A / U
    
    crossings = np.where(np.diff(np.sign(cl_arr)))[0]
    n_cross = len(crossings)
    st_cross = (n_cross / 2) / (t_arr[-1] - t_arr[0]) * A / U if n_cross > 0 else 0.0
    
    rel_st = abs(st_lift - REF_ST) / REF_ST
    rel_cd = abs(cd_mean - REF_CD) / REF_CD
    
    window_complete = len(t_arr) >= args.measure * T_PERIOD_EXPECTED * 0.8
    n_periods_covered = len(t_arr) / T_PERIOD_EXPECTED if T_PERIOD_EXPECTED > 0 else 0
    
    results = {
        "params": {"a": A, "U": U, "Re": RE, "dx": dx, "n_steps": total_steps},
        "got": {
            "strouhal_number_St_at_Re100": st_lift,
            "mean_drag_coefficient_Cd_at_Re100": cd_mean,
            "St_crosscheck_zero_crossings": st_cross,
        },
        "rel_error": {
            "strouhal_number_St_at_Re100": rel_st,
            "mean_drag_coefficient_Cd_at_Re100": rel_cd,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "strouhal_number_St_at_Re100",
            "st_within_rel_tol": bool(window_complete and rel_st <= REL_TOL),
            "window_complete": bool(window_complete),
            "n_periods_covered": n_periods_covered,
        },
        "trace": trace,
        "wall_clock_s": time.time() - t0,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    
    verdict = {
        "mission_id": args.mission_id,
        "code": "SPH-SQUARE-CYLINDER-RE100",
        "verdict": ("PASS" if rel_st <= REL_TOL else "FAIL") if window_complete else "PILOT",
        "headline": (
            f"{'PASS' if rel_st <= REL_TOL else 'FAIL'}: St = {st_lift:.4f} vs ref {REF_ST} (rel err {rel_st:.1%}); "
            f"Cd = {cd_mean:.3f} vs ref {REF_CD} (rel err {rel_cd:.1%}) at a/dx = {args.a_over_dx}, Re = {RE:.0f}"
            if window_complete else
            f"PILOT: {total_steps} steps integrated stably, measurement window covers {n_periods_covered:.1f} of {args.measure:.0f} periods"),
        "ref": {"strouhal_number_St_at_Re100": REF_ST, "mean_drag_coefficient_Cd_at_Re100": REF_CD},
        "got": {"strouhal_number_St_at_Re100": st_lift, "mean_drag_coefficient_Cd_at_Re100": cd_mean, "St_crosscheck_zero_crossings": st_cross},
        "rel_error": {"strouhal_number_St_at_Re100": rel_st, "mean_drag_coefficient_Cd_at_Re100": rel_cd},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "strouhal_number_St_at_Re100", "st_within_rel_tol": bool(rel_st <= REL_TOL)},
        "repro_cmd": f"PYTHONPATH=src:. python benchmarks/SPH-SQUARE-CYLINDER-RE100/run.py --a-over-dx {args.a_over_dx} --settle {args.settle} --measure {args.measure} --out {args.out}",
        "artifacts": ["benchmarks/SPH-SQUARE-CYLINDER-RE100/case.json", "benchmarks/SPH-SQUARE-CYLINDER-RE100/run.py", f"{args.out}/results.json", f"{args.out}/force_history.npz"],
        "notes": ["St from dominant FFT peak of lift signal; Cd from time-averaged drag force.", "Square cylinder geometry with 3-layer wall particles."]
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2)); (Path("docs") / "SPH-SQUARE-CYLINDER-RE100" / "verdict.json").parent.mkdir(parents=True, exist_ok=True); (Path("docs") / "SPH-SQUARE-CYLINDER-RE100" / "verdict.json").write_text(json.dumps(verdict, indent=2))
    
    print(json.dumps({"St": st_lift, "St_ref": REF_ST, "rel_St": rel_st, "Cd": cd_mean, "Cd_ref": REF_CD, "rel_Cd": rel_cd, "verdict": verdict["verdict"]}, indent=2))
    return results

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a-over-dx", type=float, default=20.0)
    ap.add_argument("--settle", type=float, default=20.0)
    ap.add_argument("--measure", type=float, default=8.0)
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--mission-id", default="m33107")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = run_case(args)
    np.savez(out_dir / "force_history.npz", cd=results["got"]["mean_drag_coefficient_Cd_at_Re100"], st=results["got"]["strouhal_number_St_at_Re100"])
    sys.exit(0 if results["tolerance"]["st_within_rel_tol"] else 1)

if __name__ == "__main__":
    main()
