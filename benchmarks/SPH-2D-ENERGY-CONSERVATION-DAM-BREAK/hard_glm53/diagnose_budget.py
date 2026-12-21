"""Instrumented energy-budget diagnostic for the B2 dam-break case.

Mirrors ``tensorsph.dam_break.run_case`` step for step (same config, same
operators, same symplectic-Euler integration) and adds an exact per-step
mechanical-energy budget.  For the kick-drift step v += dt a(x, v);
x += dt v(v) the identity

    E_{n+1} - E_n = dt * (P_ff + P_fw + P_visc) + A1 + A2

holds *exactly*, with

    P_ff   pressure-force power on the fluid from fluid-fluid pairs
           P = -m_i m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW.(v_i - v_j),
    P_fw   the same over fluid-wall pairs (the wall is static, v_w = 0),
    P_visc viscous power (nu = 1e-6 here, ~0),
    A1 = 0.5 dt^2 sum m |a|^2   (symplectic-Euler kick artifact, >= 0)
    A2 = dt^2 g sum m a_y       (gravity/PE sampling artifact)

``P_ff`` is split further into pairs whose *both* endpoints keep their Tait
pressure (rho > rho0) and pairs where at least one endpoint is rarefied
(rho <= rho0, Tait pressure negative, p >= 0 clamp active).  The wall
pressure/density replicate the Adami eq. 11 extrapolation used by ``rhs``.

The point: attribute the spurious growth of E_k + E_p to one specific term.

Usage:
    PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/\
hard_glm53/diagnose_budget.py --a 0.2 --t-end 0.8 --resolutions 24 \
        --json-out /tmp/budget24.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from tensorsph.dam_break import DamBreakConfig, validate_case, make_column
from tensorsph.droplet_impact import (
    VISCOUS_LAPLACIAN_FACTOR,
    apply_boundary,
    cubic_spline_kernel,
    pair_kernels,
    resolve_device,
    tait_pressure,
    wall_lattice,
    wall_mass,
)
from tensorsph.neighbor_search import PairListCache


def run_instrumented(cfg: DamBreakConfig, record_every: int = 1):
    validate_case(cfg)
    device = resolve_device(cfg.device)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    top = cfg.tank_top()
    positions, mass = make_column(cfg, device)
    wall = wall_lattice(cfg, device, top=top)
    velocity = torch.zeros_like(positions)
    initial_mass = float(mass.sum())

    h = cfg.h_factor * cfg.dx
    n = positions.shape[0]
    nw = wall.shape[0]
    skin = cfg.pair_skin_factor
    cache = (PairListCache(2.0 * h, skin * h, fluid_count=n) if skin > 0 else None)
    all_positions = torch.cat((positions, wall), dim=0)
    wall_masses = wall_mass(cfg, nw, device)
    all_mass = torch.cat((mass, wall_masses))
    bulk = cfg.rho0 * cfg.sound_speed ** 2 / cfg.gamma
    w_self = float(cubic_spline_kernel(torch.zeros(1, device=device), h)[0])

    dt = cfg.dt
    rows: list[dict] = []
    # running sums of the budget terms (J) and the exact E deltas
    cum = {"P_ff": 0.0, "P_ff_unclamped": 0.0, "P_ff_clamped": 0.0,
           "P_fw": 0.0, "P_visc": 0.0, "A1": 0.0, "A2": 0.0, "dE": 0.0,
           "P_fw_floor": 0.0, "P_fw_left": 0.0, "P_fw_right": 0.0,
           "P_fw_top": 0.0}
    E_prev = None
    escaped_events = 0

    for step in range(cfg.steps + 1):
        if cache is not None:
            all_positions[:n] = positions
            pairs, _ = cache.get(all_positions)
        else:
            pairs = None
        density, _, acc = rhs_wrap(positions, velocity, mass, cfg, pairs, wall)

        # ---- pair-level bookkeeping (replicates rhs internals) ----
        all_pos = torch.cat((positions, wall), dim=0)
        i, j = pairs.unbind(dim=1)
        delta = all_pos[i] - all_pos[j]
        wij, grad_w = pair_kernels(delta, h)
        rho_all = torch.zeros(n + nw, dtype=pos_dtype(positions), device=device)
        rho_all[:n] = mass * w_self
        rho_all = rho_all.index_add(0, i, all_mass[j] * wij)
        rho_all = rho_all.index_add(0, j, all_mass[i] * wij)
        rho = rho_all[:n].clamp_min(0.1 * cfg.rho0)
        pressure = tait_pressure(rho, cfg)
        # wall extrapolation (Adami eq. 11 with the body term), as in rhs
        i_fluid = i < n
        crossing = i_fluid != (j < n)
        fluid_idx = torch.where(i_fluid, i, j)
        wall_idx = (torch.where(i_fluid, j, i) - n).clamp_(0, nw - 1)
        weight = torch.where(crossing, wij, torch.zeros_like(wij))
        dy = torch.where(i_fluid, -delta[:, 1], delta[:, 1])
        body = -cfg.gravity * dy
        source = pressure[fluid_idx] + rho[fluid_idx] * body
        num = torch.zeros(nw, dtype=positions.dtype, device=device)
        den = torch.zeros(nw, dtype=positions.dtype, device=device)
        num = num.index_add(0, wall_idx, source * weight)
        den = den.index_add(0, wall_idx, weight)
        p_wall = (num / den.clamp_min(1.0e-30)).clamp_min(0.0)
        rho_wall = (cfg.rho0 * (p_wall / bulk + 1.0).pow(1.0 / cfg.gamma)
                    ).clamp_min(cfg.rho0)
        pressure_all = torch.cat((pressure, p_wall))
        density_all = torch.cat((rho, rho_wall))

        v_all = torch.cat((velocity, torch.zeros_like(wall)), dim=0)
        dv = v_all[i] - v_all[j]
        gwd = (grad_w * dv).sum(dim=1)
        omega = (pressure_all[i] / density_all[i].square()
                 + pressure_all[j] / density_all[j].square())
        pair_power = -(all_mass[i] * all_mass[j] * omega * gwd)
        ff = (i < n) & (j < n)
        fw = ~ff
        # a fluid endpoint is clamped iff rho <= rho0 (Tait p would be < 0);
        # wall endpoints never clamp (rho_wall >= rho0 by construction)
        f_clamped = ((i < n) & (rho_all[i] <= cfg.rho0)) | ((j < n) & (rho_all[j] <= cfg.rho0))
        P_ff = float(pair_power[ff].sum())
        P_ff_unclamped = float(pair_power[ff & ~f_clamped].sum())
        P_ff_clamped = float(pair_power[ff & f_clamped].sum())
        P_fw = float(pair_power[fw].sum())
        # split the wall pair power by wall segment: floor (y<0), left (x<0),
        # right (x>pool_width), top (y>tank_top)
        wj = j[fw] - n
        wpos = wall[wj]
        pw = pair_power[fw]
        seg_floor = wpos[:, 1] < 0.0
        seg_left = (~seg_floor) & (wpos[:, 0] <= 0.0)
        seg_right = (~seg_floor) & (wpos[:, 0] >= cfg.pool_width)
        seg_top = (~seg_floor) & (~seg_left) & (~seg_right)
        P_fw_floor = float(pw[seg_floor].sum())
        P_fw_left = float(pw[seg_left].sum())
        P_fw_right = float(pw[seg_right].sum())
        P_fw_top = float(pw[seg_top].sum())

        # viscous power (fluid-fluid pairs only: wall_friction = 0)
        fluid_pair = ff
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * cfg.viscosity
                      * fluid_pair.to(positions.dtype))[:, None]
        denom = delta.square().sum(dim=1) + 0.01 * h * h
        laplace_weight = torch.relu(-(delta * grad_w).sum(dim=1)) / denom
        vi = (-visc_scale * dv * (all_mass[j] / density_all[j] * laplace_weight)[:, None])
        vj = (visc_scale * dv * (all_mass[i] / density_all[i] * laplace_weight)[:, None])
        work_i = torch.where(ff, all_mass[i] * (v_all[i] * vi).sum(dim=1), torch.zeros_like(wij))
        work_j = torch.where(ff, all_mass[j] * (v_all[j] * vj).sum(dim=1), torch.zeros_like(wij))
        P_visc = float((work_i + work_j).sum())

        # sampled mechanical energy at the state (x_n, v_n)
        KE = float(0.5 * (mass[:, None] * velocity.square()).sum())
        PE = float((mass * cfg.gravity * positions[:, 1]).sum())
        E = KE + PE
        # internal energy of the clamped EOS (u = int_{rho0}^{rho} p/s^2 ds,
        # p clamped at 0 => u = 0 for rho <= rho0)
        over = (rho / cfg.rho0).clamp_min(1.0)
        u = bulk * ((over.pow(cfg.gamma - 1) - 1.0) / (cfg.gamma - 1.0)
                    + 1.0 / (over * cfg.rho0) - 1.0 / cfg.rho0)
        U = float((mass * u).sum())

        if E_prev is None:
            dE = 0.0
        else:
            dE = E - E_prev
        A1 = 0.5 * dt * dt * float((mass[:, None] * acc.square()).sum())
        A2 = dt * dt * cfg.gravity * float((mass * acc[:, 1]).sum())
        pred = dt * (P_ff + P_fw + P_visc) + A1 + A2
        if E_prev is not None:
            cum["resid"] = cum.get("resid", 0.0) + (dE - pred)
            cum["resid_sq"] = cum.get("resid_sq", 0.0) + (dE - pred) ** 2
            cum["resid_max"] = max(cum.get("resid_max", 0.0), abs(dE - pred))
            cum["P_ff"] += dt * P_ff
            cum["P_ff_unclamped"] += dt * P_ff_unclamped
            cum["P_ff_clamped"] += dt * P_ff_clamped
            cum["P_fw"] += dt * P_fw
            cum["P_visc"] += dt * P_visc
            cum["A1"] += A1
            cum["A2"] += A2
            cum["dE"] += dE
            cum["P_fw_floor"] += dt * P_fw_floor
            cum["P_fw_left"] += dt * P_fw_left
            cum["P_fw_right"] += dt * P_fw_right
            cum["P_fw_top"] += dt * P_fw_top
        E_prev = E

        if step % record_every == 0 or step == cfg.steps:
            rows.append({
                "_acc_check": float(acc.abs().max()),
                "step": step, "time": step * dt, "KE": KE, "PE": PE, "E": E,
                "E_over_E0": E / (cfg.rho0 * cfg.gravity * cfg.column_width
                                  * cfg.column_height ** 2 / 2.0),
                "U_clamped": U, "P_ff": P_ff, "P_ff_unclamped": P_ff_unclamped,
                "P_ff_clamped": P_ff_clamped, "P_fw": P_fw, "P_visc": P_visc,
                "P_fw_floor": P_fw_floor, "P_fw_left": P_fw_left,
                "P_fw_right": P_fw_right, "P_fw_top": P_fw_top,
                "A1": A1, "A2": A2, "pred_dE": pred, "dE": dE,
            })

        if step == cfg.steps:
            break
        velocity = velocity + dt * acc
        positions = positions + dt * velocity
        # the row's pred predicts E_{n+1} - E_n; measure it on the same
        # transition (before apply_boundary, which is accounted separately)
        E_next = float(0.5 * (mass[:, None] * velocity.square()).sum()) \
                 + float((mass * cfg.gravity * positions[:, 1]).sum())
        if rows and rows[-1]["step"] == step:
            rows[-1]["dE"] = E_next - E
            rows[-1]["dE_raw_sampled"] = dE
        # apply_boundary is part of the scheme: zeroing a normal velocity or
        # clamping a position changes E outside the pair budget, so account
        # for it explicitly (the wall does the missing work).
        v_before = velocity.clone()
        y_before = positions[:, 1].clone()
        pos_x_before = positions[:, 0].clone()
        escaped = apply_boundary(positions, velocity, cfg, top=top)
        # apply_boundary clamps positions and zeroes normal velocities even
        # inside the tolerance band (escaped only counts excursions beyond
        # 0.25 dx), so account for its energy change every step
        dKE_b = float(0.5 * (mass[:, None] * (velocity.square() - v_before.square())).sum())
        dPE_b = float((mass * cfg.gravity * (positions[:, 1] - y_before)).sum())
        cum["dKE_b"] = cum.get("dKE_b", 0.0) + dKE_b
        cum["dPE_b"] = cum.get("dPE_b", 0.0) + dPE_b
        cum["clamp_events"] = cum.get("clamp_events", 0.0) + float(
            ((positions[:, 1] != y_before).sum() + (positions[:, 0] != pos_x_before).sum()))
        if dKE_b + dPE_b != 0.0:
            cum["P_fw"] += dKE_b + dPE_b
            if rows and rows[-1]["step"] == step:
                rows[-1]["P_fw"] += dKE_b + dPE_b
                rows[-1]["pred_dE"] += dKE_b + dPE_b
        if escaped:
            escaped_events += escaped

    cum["escaped_events"] = escaped_events
    return rows, cum, initial_mass


def pos_dtype(t):
    return t.dtype


def rhs_wrap(pos, vel, mass, cfg, pairs, wall):
    """Call the real rhs (keeps the solver bit-identical to the benchmark)."""
    from tensorsph.droplet_impact import rhs
    return rhs(pos, vel, mass, cfg, pairs=pairs, wall=wall, dt=cfg.dt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[24.0])
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--nu", type=float, default=1.0e-6)
    parser.add_argument("--rho0", type=float, default=1000.0)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--tank-width", type=float, default=None)
    parser.add_argument("--max-courant", type=float, default=0.3)
    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out = {"params": {"a": args.a, "t_end": args.t_end, "c0": args.c0,
                      "resolutions": args.resolutions},
           "runs": []}
    for Hdx in sorted(args.resolutions):
        dx = (2.0 * args.a) / Hdx
        cfg = DamBreakConfig(
            dx=dx,
            pool_width=(args.tank_width if args.tank_width is not None
                        else 10.0 * args.a),
            column_width=args.a,
            column_height=2.0 * args.a,
            sound_speed=args.c0,
            rho0=args.rho0,
            gravity=args.g,
            viscosity=args.nu,
            max_courant=args.max_courant,
            device="cpu",
            wall_friction=0.0,
            density_diffusion=0.0,
            adaptive_dt=False,
            hydrostatic_init=False,
        )
        cfg.dt = cfg.dt_from_courant()
        cfg.steps = int(round(args.t_end / cfg.dt))
        cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
        started = time.perf_counter()
        rows, cum, mass0 = run_instrumented(cfg, record_every=args.record_every)
        elapsed = time.perf_counter() - started
        E0 = 2.0 * args.rho0 * args.g * args.a ** 3
        summary = {
            "H_over_dx": Hdx, "dx": dx, "dt": cfg.dt, "steps": cfg.steps,
            "initial_mass": mass0, "elapsed_seconds": elapsed,
            "E0_exact": E0,
            "E_final": rows[-1]["E"], "max_E_over_E0": max(r["E_over_E0"] for r in rows),
            "budget_J": cum,
            "closure_residual_J": cum["dE"] - (cum["P_ff"] + cum["P_fw"]
                                               + cum["P_visc"] + cum["A1"] + cum["A2"]),
        }
        out["runs"].append({"summary": summary, "rows": rows})
        print(f"H/dx={Hdx:g}: max E/E0={summary['max_E_over_E0']:.4f} "
              f"E_end/E0={rows[-1]['E_over_E0']:.4f} ({elapsed:.0f} s)")
        print("  budget (J): " + "  ".join(
            f"{k}={v:+.3f}" for k, v in cum.items()))
        print(f"  closure residual = {summary['closure_residual_J']:.2e} J "
              f"(must be ~0: the budget is an identity)")

    json_path = args.json_out
    if json_path is None:
        json_path = os.path.join(here, "budget.json")
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w") as fh:
        json.dump(out, fh)
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
