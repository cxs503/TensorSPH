"""Instrument the isolated Hard-H8 run without changing production files.

The wrappers below are installed only for the duration of ``run_case``.  They
record the discrete mechanical/internal energy budget and split pressure power
into fluid-fluid and fluid-wall contributions.  This is diagnostic code, not a
solver patch.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import tensorsph.dam_break as dam_break
import tensorsph.droplet_impact as di
from tensorsph.dam_break import DamBreakConfig, run_case


def _wall_density(p_wall: torch.Tensor, cfg: DamBreakConfig) -> torch.Tensor:
    bulk = cfg.rho0 * cfg.sound_speed**2 / cfg.gamma
    return (cfg.rho0 * (p_wall / bulk + 1.0).pow(1.0 / cfg.gamma)).clamp_min(cfg.rho0)


def instrumented_run(cfg: DamBreakConfig) -> dict:
    """Run ``cfg`` and return energy/power diagnostics at solver output steps."""
    torch.set_num_threads(1)
    records: list[dict] = []
    state = {
        "call": 0,
        "mass": None,
        "dt": cfg.dt,
        "cum_ff": 0.0,
        "cum_fw": 0.0,
        "cum_visc": 0.0,
        "cum_grav": 0.0,
        "cum_boundary": 0.0,
        "boundary_ke": 0.0,
        "boundary_pe": 0.0,
        "boundary_events": 0,
        "prev_pos": None,
        "prev_vel": None,
        "prev_p_ff": None,
        "prev_p_fw": None,
        "prev_p_visc": None,
        "prev_dt": None,
        "prev_boundary": None,
        "exact_cum_ff": 0.0,
        "exact_cum_fw": 0.0,
        "exact_cum_visc": 0.0,
        "exact_cum_grav": 0.0,
        "exact_cum_boundary": 0.0,
    }

    original_rhs = dam_break.rhs
    original_boundary = dam_break.apply_boundary

    def rhs_wrapper(pos, vel, mass, cfg_, pairs=None, wall=None, dt=None, **kwargs):
        kwargs["split"] = True
        rho, pressure, acc, loads = original_rhs(
            pos, vel, mass, cfg_, pairs=pairs, wall=wall, dt=dt, **kwargs
        )
        state["mass"] = mass
        step_dt = cfg_.dt if dt is None else float(dt)
        state["dt"] = step_dt
        n = pos.shape[0]
        nw = 0 if wall is None else wall.shape[0]
        h = cfg_.h_factor * cfg_.dx

        p_all = pressure
        rho_all = rho
        if nw:
            p_wall = loads["face_pressure"]
            rho_wall = _wall_density(p_wall, cfg_)
            p_all = torch.cat((pressure, p_wall))
            rho_all = torch.cat((rho, rho_wall))
            all_pos = torch.cat((pos, wall))
            all_mass = torch.cat((mass, di.wall_mass(cfg_, nw, pos.device)))
            all_vel = torch.cat((vel, torch.zeros_like(wall)))
        else:
            all_pos, all_mass, all_vel = pos, mass, vel

        i, j = pairs.unbind(dim=1)
        delta = all_pos[i] - all_pos[j]
        _, grad_w = di.pair_kernels(delta, h)
        pressure_term = (
            p_all[i] / rho_all[i].square()
            + p_all[j] / rho_all[j].square()
        )
        pair_power = (
            -all_mass[i]
            * all_mass[j]
            * pressure_term
            * (grad_w * (all_vel[i] - all_vel[j])).sum(dim=1)
        )
        ff = (i < n) & (j < n)
        fw = (i < n) != (j < n)
        p_ff = float(pair_power[ff].sum())
        p_fw = float(pair_power[fw].sum())
        p_total = float((mass[:, None] * vel * acc).sum())
        p_grav = float(-cfg_.gravity * (mass * vel[:, 1]).sum())
        p_visc = p_total - p_ff - p_fw - p_grav

        state["cum_ff"] += step_dt * p_ff
        state["cum_fw"] += step_dt * p_fw
        state["cum_visc"] += step_dt * p_visc
        state["cum_grav"] += step_dt * p_grav

        # Exact discrete work over the preceding semi-implicit Euler step.
        # The left-Riemann powers above are useful diagnostics, but for stiff
        # pressure accelerations they differ from the actual KE change by an
        # O(dt) term.  Here ΔKE and ΔPE are differenced exactly and viscosity
        # uses the trapezoidal power; pressure is the residual.
        if state["prev_pos"] is not None:
            prev_pos = state["prev_pos"]
            prev_vel = state["prev_vel"]
            prev_dt = state["prev_dt"]
            dke = (
                0.5 * (mass[:, None] * vel.square()).sum()
                - 0.5 * (mass[:, None] * prev_vel.square()).sum()
            )
            dpe = (
                (mass * cfg_.gravity * pos[:, 1]).sum()
                - (mass * cfg_.gravity * prev_pos[:, 1]).sum()
            )
            boundary_step = state["cum_boundary"] - state["prev_boundary"]
            gravity_step = -float(dpe)
            visc_step = 0.5 * prev_dt * (state["prev_p_visc"] + p_visc)
            pressure_step = float(dke) - gravity_step - boundary_step - visc_step
            avg_ff = 0.5 * prev_dt * (state["prev_p_ff"] + p_ff)
            avg_fw = 0.5 * prev_dt * (state["prev_p_fw"] + p_fw)
            avg_sum = avg_ff + avg_fw
            if abs(avg_sum) > 1.0e-20:
                ff_step = pressure_step * avg_ff / avg_sum
                fw_step = pressure_step - ff_step
            else:
                ff_step = 0.5 * pressure_step
                fw_step = 0.5 * pressure_step
            state["exact_cum_ff"] += ff_step
            state["exact_cum_fw"] += fw_step
            state["exact_cum_visc"] += visc_step
            state["exact_cum_grav"] += gravity_step
            state["exact_cum_boundary"] += boundary_step

        state["prev_pos"] = pos.detach().clone()
        state["prev_vel"] = vel.detach().clone()
        state["prev_p_ff"] = p_ff
        state["prev_p_fw"] = p_fw
        state["prev_p_visc"] = p_visc
        state["prev_dt"] = step_dt
        state["prev_boundary"] = state["cum_boundary"]

        call = state["call"]
        if call % cfg.output_every == 0:
            ke = float(0.5 * (mass[:, None] * vel.square()).sum())
            pe = float((mass * cfg_.gravity * pos[:, 1]).sum())
            ratio = rho.double() / cfg_.rho0
            # Thermodynamically consistent Tait internal energy obtained by
            # integrating de/drho = p/rho^2 from rho0.  The production EOS
            # clamps p to zero for rarefaction, so the one-sided energy is
            # zero for rho <= rho0 and uses the integral above for compression.
            tait_shape = (
                ratio.pow(cfg_.gamma - 1.0)
                + (cfg_.gamma - 1.0) / ratio
                - cfg_.gamma
            )
            e_int_two = float((
                mass.double()
                * cfg_.sound_speed**2
                / (cfg_.gamma * (cfg_.gamma - 1.0))
                * tait_shape
            ).sum())
            e_int_one = float((
                mass.double()
                * cfg_.sound_speed**2
                / (cfg_.gamma * (cfg_.gamma - 1.0))
                * torch.where(ratio > 1.0, tait_shape.clamp_min(0.0),
                              torch.zeros_like(tait_shape))
            ).sum())
            records.append({
                "step": call,
                "time": float(call * step_dt),
                "kinetic": ke,
                "potential": pe,
                "mechanical": ke + pe,
                "internal_tait_two_sided": e_int_two,
                "internal_tait_one_sided": e_int_one,
                "total_two_sided": ke + pe + e_int_two,
                "total_one_sided": ke + pe + e_int_one,
                "rho_min": float(ratio.min()),
                "rho_max": float(ratio.max()),
                "compressed_mass_fraction": float(
                    mass.double()[ratio > 1.0].sum() / mass.double().sum()
                ),
                "pressure_power_ff": p_ff,
                "pressure_power_fw": p_fw,
                "viscous_power": p_visc,
                "gravity_power": p_grav,
                "cum_pressure_work_ff": state["cum_ff"],
                "cum_pressure_work_fw": state["cum_fw"],
                "cum_viscous_work": state["cum_visc"],
                "cum_gravity_work": state["cum_grav"],
                "cum_boundary_work": state["cum_boundary"],
                "exact_cum_pressure_work_ff": state["exact_cum_ff"],
                "exact_cum_pressure_work_fw": state["exact_cum_fw"],
                "exact_cum_viscous_work": state["exact_cum_visc"],
                "exact_cum_gravity_work": state["exact_cum_grav"],
                "exact_cum_boundary_work": state["exact_cum_boundary"],
                "boundary_ke_change": state["boundary_ke"],
                "boundary_pe_change": state["boundary_pe"],
                "boundary_events": state["boundary_events"],
            })
        state["call"] += 1
        return rho, pressure, acc

    def boundary_wrapper(pos, vel, cfg_, top=None):
        mass = state["mass"]
        before_ke = float(0.5 * (mass[:, None] * vel.square()).sum())
        before_pe = float((mass * cfg_.gravity * pos[:, 1]).sum())
        count = original_boundary(pos, vel, cfg_, top=top)
        after_ke = float(0.5 * (mass[:, None] * vel.square()).sum())
        after_pe = float((mass * cfg_.gravity * pos[:, 1]).sum())
        state["cum_boundary"] += (after_ke + after_pe) - (before_ke + before_pe)
        state["boundary_ke"] += after_ke - before_ke
        state["boundary_pe"] += after_pe - before_pe
        state["boundary_events"] += count
        return count

    dam_break.rhs = rhs_wrapper
    dam_break.apply_boundary = boundary_wrapper
    try:
        run = run_case(cfg)
    finally:
        dam_break.rhs = original_rhs
        dam_break.apply_boundary = original_boundary

    e0 = 2.0 * cfg.rho0 * cfg.gravity * cfg.column_width**3
    for row in records:
        row["E_over_E0"] = row["mechanical"] / e0
        row["total_two_sided_over_E0"] = row["total_two_sided"] / e0
        row["total_one_sided_over_E0"] = row["total_one_sided"] / e0
    return {
        "E0_exact_J_per_m": e0,
        "steps_taken": run.steps_taken,
        "simulated_time": run.simulated_time,
        "front_end_m": run.front[-1],
        "wall_impact_time": run.wall_impact_time,
        "max_E_over_E0": max(row["E_over_E0"] for row in records),
        "records": records,
    }


def make_cfg(a: float, hdx: float, t_end: float, viscosity: float) -> DamBreakConfig:
    dx = 2.0 * a / hdx
    cfg = DamBreakConfig(
        dx=dx,
        pool_width=10.0 * a,
        column_width=a,
        column_height=2.0 * a,
        sound_speed=20.0,
        rho0=1000.0,
        gravity=9.81,
        viscosity=viscosity,
        max_courant=0.3,
        device="cpu",
        wall_friction=0.0,
        density_diffusion=0.0,
        adaptive_dt=False,
        hydrostatic_init=False,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(round(t_end / cfg.dt))
    cfg.output_every = max(1, int(round(0.001 / cfg.dt)))
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.2)
    parser.add_argument("--t-end", type=float, default=0.8)
    parser.add_argument("--resolutions", type=float, nargs="+", default=[16.0, 24.0])
    parser.add_argument("--viscosity", type=float, default=1.0e-6)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for hdx in args.resolutions:
        print(f"instrumenting H/dx={hdx:g}", flush=True)
        cfg = make_cfg(args.a, hdx, args.t_end, args.viscosity)
        result = instrumented_run(cfg)
        result["H_over_dx"] = float(hdx)
        result["dx"] = cfg.dx
        result["dt"] = cfg.dt
        results.append(result)
        print(
            f"  max E/E0={result['max_E_over_E0']:.6f}, "
            f"records={len(result['records'])}",
            flush=True,
        )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
