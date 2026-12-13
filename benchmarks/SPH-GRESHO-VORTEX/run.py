#!/usr/bin/env python3
"""BENCH-SPH-GRESHO-VORTEX (round 2, mission m31788): one-click driver.

Everything physical is the library's own: :mod:`tensorsph.gresho` builds the
analytic reference (derived, never transcribed) and the WCSPH right-hand side
is the verification-ladder one (:func:`tensorsph.vv.tgv.tgv_rhs`).  This script
only sequences the resolution ladder and reads the spec quantities off the
simulated field.

The integration loop mirrors :func:`tensorsph.gresho.run_gresho` step for step
(semi-implicit Euler, fixed ``dt`` from the acoustic Courant limit, periodic
minimum-image neighbour lists rebuilt every ``rebuild_every`` steps) and
additionally captures the **final particle state**, so the two spec reference
quantities are measured on the simulated field at ``t_end``:

* ``peak_tangential_velocity_at_rc`` -- max of the azimuthally averaged
  tangential-velocity profile (for the exact profile the peak sits at ``r_c``
  and equals ``U0``);
* ``ambient_pressure_at_ro`` -- mass-weighted pressure of the shell
  ``[r_o - h, r_o + h]`` (for the exact field ``p`` is constant there).

Tolerance quantities (spec ``tolerance.quantity``), both must be <= 5 %:

* ``velocity_profile_rms_error_pct_at_t_end`` -- RMS of the binned
  azimuthally-averaged profile error at ``t_end`` (library
  :func:`tensorsph.gresho.radial_profile_error`);
* ``spurious_acceleration_L2_over_U2_ro`` -- L2 of the discrete acceleration
  residual at ``t = 0`` (library :func:`tensorsph.gresho.spurious_acceleration`,
  ``a_residual_rms``) normalised by the centripetal scale ``U0^2/r_o``
  (``a_ref`` in the same dict).

Stages (one-click repro):

    PYTHONPATH=src python benchmarks/SPH-GRESHO-VORTEX/run.py --stage matrix
    PYTHONPATH=src python benchmarks/SPH-GRESHO-VORTEX/run.py --stage accept

Results land in ``benchmarks/SPH-GRESHO-VORTEX/results/`` (tracked: the repo
``.gitignore`` excludes ``runs/`` and ``artifacts/``, so evidence written
there is silently dropped by the merge gate -- lesson from m16452).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from tensorsph.gresho import (GreshoConfig, analytic_reference,  # noqa: E402
                              analytic_velocity, angular_momentum,
                              enstrophy_lattice, kinetic_energy,
                              make_state, radius, radial_profile_error,
                              spurious_acceleration, tangential_velocity,
                              u_theta, velocity_error_pct)
from tensorsph.vv.tgv import minimum_image, periodic_pairs, tgv_rhs  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CASE = json.loads((Path(__file__).resolve().parent / "case.json").read_text())
MISSION_ID = CASE["mission_id"]
ROUND = CASE["round"]
REL_TOL = float(CASE["tolerance"]["rel_tol"])
RESOLUTIONS = [float(x) for x in CASE["params"]["resolutions_dx"]]
T_END = float(CASE["params"]["t_end"])


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(type(obj))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default,
                               sort_keys=False) + "\n")


def environment() -> dict:
    import platform
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "nproc": os.cpu_count(),
        "cwd": str(Path.cwd()),
    }


# --------------------------------------------------------------------------- #
# Field readers for the two spec reference quantities
# --------------------------------------------------------------------------- #
def fine_profile(pos: torch.Tensor, vel: torch.Tensor, mass: torch.Tensor,
                 cfg: GreshoConfig, bins: int = 40) -> list:
    """Mass-weighted azimuthally averaged tangential-velocity profile.

    Same construction as :func:`tensorsph.gresho.radial_profile_error` (which
    gates on 16 bins) but with more bins so the peak near ``r_c`` is resolved.
    """
    r = radius(pos, cfg)
    vt = tangential_velocity(pos, vel, cfg)
    edges = torch.linspace(0.0, cfg.r_outer, bins + 1, dtype=pos.dtype,
                           device=pos.device)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (r >= lo) & (r < hi)
        count = int(mask.sum())
        if count < 2:
            continue
        m = mass[mask]
        measured = float((vt[mask] * m).sum() / m.sum())
        mid = 0.5 * (float(lo) + float(hi))
        exact = float(u_theta(torch.tensor([mid], dtype=pos.dtype,
                                           device=pos.device), cfg)[0])
        rows.append({"r": mid, "measured": measured, "exact": exact,
                     "count": count})
    return rows


def pressure_shell(pos: torch.Tensor, pressure: torch.Tensor,
                   mass: torch.Tensor, cfg: GreshoConfig) -> dict:
    """Mass-weighted pressure of the shell ``[r_o - h, r_o + h]``."""
    r = radius(pos, cfg)
    h = cfg.h()
    mask = (r >= cfg.r_outer - h) & (r <= cfg.r_outer + h)
    m = mass[mask]
    return {"p": float((pressure[mask] * m).sum() / m.sum()),
            "count": int(mask.sum()),
            "r_lo": cfg.r_outer - h, "r_hi": cfg.r_outer + h}


def pressure_profile(pos: torch.Tensor, pressure: torch.Tensor,
                     mass: torch.Tensor, cfg: GreshoConfig,
                     bins: int = 40) -> list:
    """Mass-weighted pressure profile over ``[0, 0.5*L]`` (the ambient region
    beyond ``r_o`` is included so the constant-plateau check is visible)."""
    r = radius(pos, cfg)
    edges = torch.linspace(0.0, 0.5 * cfg.L, bins + 1, dtype=pos.dtype,
                           device=pos.device)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (r >= lo) & (r < hi)
        count = int(mask.sum())
        if count < 2:
            continue
        m = mass[mask]
        measured = float((pressure[mask] * m).sum() / m.sum())
        mid = 0.5 * (float(lo) + float(hi))
        rows.append({"r": mid, "measured": measured, "count": count})
    return rows


# --------------------------------------------------------------------------- #
# One ladder rung: the run_gresho loop + final-state capture
# --------------------------------------------------------------------------- #
def run_one(dx: float, t_end: float) -> dict:
    cfg = GreshoConfig(dx=dx, t_end=t_end)
    table = analytic_reference(cfg)
    state = make_state(cfg, init_mode="analytic", pressure_scale=1.0,
                       table=table)
    pos, vel, mass = state["pos"], state["vel"], state["mass"]
    pos_abs = pos.clone()
    r0 = radius(pos, cfg)
    e0 = kinetic_energy(vel, mass)
    lz0 = angular_momentum(pos_abs, vel, mass, cfg)
    ens = enstrophy_lattice(vel, cfg)
    initial_acc = spurious_acceleration(cfg, init_mode="analytic",
                                        pressure_scale=1.0)

    dt = cfg.dt()
    steps = max(1, int(math.ceil(t_end / dt)))
    dt = t_end / steps
    h = cfg.h()
    cutoff = 2.0 * h + cfg.skin_factor * h
    pairs = periodic_pairs(pos, cutoff, cfg.L)

    times, errors, energies, lz_series, p_series, profile_rms = [], [], [], [], [], []
    t = 0.0
    final = None
    for step in range(steps + 1):
        if step % cfg.rebuild_every == 0:
            pairs = periodic_pairs(pos, cutoff, cfg.L)
        rho_step, pressure_step, acc = tgv_rhs(pos, vel, mass, cfg, pairs=pairs)
        if step % cfg.sample_every == 0 or step == steps:
            times.append(t)
            errors.append(velocity_error_pct(
                vel, mass, analytic_velocity(pos, cfg, table=table)))
            energies.append(kinetic_energy(vel, mass))
            lz_series.append(angular_momentum(pos_abs, vel, mass, cfg))
            p_series.append(float(torch.linalg.vector_norm(
                (mass[:, None] * vel).sum(dim=0))))
            profile_rms.append(radial_profile_error(
                pos, vel, mass, cfg, table)["rms_pct"])
        if step == steps:
            final = (pos, vel, rho_step, pressure_step)
            break
        vel = vel + dt * acc
        pos_abs = pos_abs + dt * vel
        pos = torch.remainder(pos + dt * vel, cfg.L)
        t += dt

    pos_f, vel_f, rho_f, p_f = final
    prof16 = radial_profile_error(pos_f, vel_f, mass, cfg, table)
    fine = fine_profile(pos_f, vel_f, mass, cfg, bins=40)
    shell = pressure_shell(pos_f, p_f, mass, cfg)
    pprof = pressure_profile(pos_f, p_f, mass, cfg, bins=40)
    npz = RESULTS / f"final_state_dx{cfg.dx:g}.npz"
    torch.save({"pos": pos_f.cpu(), "vel": vel_f.cpu(),
                "pressure": p_f.cpu(), "mass": mass.cpu(),
                "dx": cfg.dx, "t_end": t_end}, npz)
    peak = max(row["measured"] for row in fine)
    at_rc = min(fine, key=lambda row: abs(row["r"] - cfg.r_core))["measured"]

    e_end = energies[-1]
    decay_rate = (math.log(e0) - math.log(max(e_end, 1e-300))) / t_end
    nu_eff = (decay_rate * e0 / (cfg.rho0 * ens["enstrophy"])
              if ens["enstrophy"] > 0.0 else float("inf"))
    lz_drift = max(abs(v - lz0) for v in lz_series) / max(abs(lz0), 1e-300)
    mom_scale = float((mass[:, None] * vel_f.abs()).abs().sum())
    mom_drift = max(p_series) / mom_scale if mom_scale > 0.0 else float("nan")
    mig = (torch.linalg.vector_norm(pos_abs - torch.tensor(
        cfg.centre, dtype=pos_abs.dtype, device=pos_abs.device), dim=-1) - r0)
    rho_rms_end = float(((rho_f - cfg.rho0).square() / cfg.rho0 ** 2).mean().sqrt())

    return {
        "case": "gresho_chan_vortex_2d_periodic",
        "config": {
            "L": cfg.L, "dx": cfg.dx, "h_over_dx": cfg.h_factor,
            "particles": state["particles"], "steps": steps, "dt": dt,
            "t_end": t_end, "viscosity": cfg.viscosity, "U0": cfg.u_max,
            "sound_speed": cfg.sound_speed, "gamma": cfg.gamma,
            "rho0": cfg.rho0, "r_core": cfg.r_core, "r_outer": cfg.r_outer,
            "mach": cfg.u_max / cfg.sound_speed, "dtype": cfg.dtype,
            "turnover_time": cfg.turnover_time(),
            "turns_simulated": t_end / cfg.turnover_time(),
        },
        "reference": {
            "p_ambient_pa": table["p_ambient"],
            "radial_balance_residual_rel": table["radial_balance_residual_rel"],
            "a_reference": cfg.a_reference(),
            "citation": table["citation"],
        },
        "initial": {
            "init_density_rel_error_max": state["init_density_rel_error_max"],
            "spurious_acceleration_pct": initial_acc["a_pct"],
            "spurious_acceleration_max_pct": initial_acc["a_residual_max_pct"],
            "a_residual_rms": initial_acc["a_residual_rms"],
            "a_exact_rms": initial_acc["a_exact_rms"],
            "a_ref": initial_acc["a_ref"],
            "energy": e0, "angular_momentum": lz0,
        },
        "measured": {
            "velocity_error_pct_end": errors[-1],
            "velocity_error_pct_max": max(errors),
            "profile_error_pct_rms": prof16["rms_pct"],
            "profile_error_pct_rms_max": max(profile_rms),
            "peak_tangential_velocity_at_rc": peak,
            "u_theta_at_rc": at_rc,
            "ambient_pressure_at_ro": shell["p"],
            "pressure_shell_count": shell["count"],
            "energy_ratio": e_end / e0 if e0 > 0.0 else float("nan"),
            "decay_rate": decay_rate,
            "equivalent_viscosity": nu_eff,
            "equivalent_reynolds": (cfg.u_max * cfg.r_outer / nu_eff
                                    if nu_eff > 0.0 else float("inf")),
            "angular_momentum_drift_rel": lz_drift,
            "linear_momentum_drift_rel": mom_drift,
            "radial_migration_max_rel_router": float(mig.abs().max()) / cfg.r_outer,
            "density_rms_over_rho0_end": rho_rms_end,
        },
        "series": {
            "time": times, "velocity_error_pct": errors,
            "energy_ratio": [e / e0 for e in energies],
            "angular_momentum": lz_series,
            "profile_error_pct": profile_rms,
        },
        "profile_fine": fine,
        "pressure_profile": pprof,
        "final_state_npz": str(npz),
        "wall_seconds": None,
    }


def stage_matrix(args) -> int:
    resolutions = [float(x) for x in args.resolutions.split(",")]
    t_end = float(args.t_end)
    started = time.time()
    rows = []
    for dx in resolutions:
        t0 = time.time()
        run = run_one(dx, t_end)
        run["wall_seconds"] = time.time() - t0
        write_json(RESULTS / f"dx{dx:g}.json", run)
        m = run["measured"]
        rows.append({"dx": dx, "particles": run["config"]["particles"],
                     "steps": run["config"]["steps"],
                     "spurious_acceleration_pct":
                         run["initial"]["spurious_acceleration_pct"],
                     "velocity_error_pct_end": m["velocity_error_pct_end"],
                     "profile_error_pct_rms": m["profile_error_pct_rms"],
                     "wall_seconds": run["wall_seconds"]})
        print(f"[matrix] dx={dx:g} particles={run['config']['particles']} "
              f"a={run['initial']['spurious_acceleration_pct']:.3f}% "
              f"profile_rms={m['profile_error_pct_rms']:.3f}% "
              f"u_peak={m['peak_tangential_velocity_at_rc']:.4f} "
              f"p_ro={m['ambient_pressure_at_ro']:.2f} Pa "
              f"wall={run['wall_seconds']:.1f}s", flush=True)

    # --- t=0 controls on the coarsest rung (no time integration) ---------- #
    dx_ctl = resolutions[0]
    cfg = GreshoConfig(dx=dx_ctl, t_end=t_end)
    controls = {
        "forward": spurious_acceleration(cfg, init_mode="analytic"),
        "reverse": spurious_acceleration(cfg, init_mode="uniform"),
        "half_pressure": spurious_acceleration(cfg, init_mode="analytic",
                                               pressure_scale=0.5),
        "dx": dx_ctl,
    }
    controls["half_pressure"]["note"] = (
        "pressure field scaled by 0.5: the balance error must grow, which "
        "shows the metric responds to the pressure field and not to lattice "
        "noise")
    write_json(RESULTS / "controls.json", controls)

    # --- analytic reference (self-verified, derived in code) --------------- #
    ref = analytic_reference(GreshoConfig(dx=dx_ctl, t_end=t_end))
    table = {"r": ref["r"][::100].tolist(),
             "u_theta": ref["u_theta"][::100].tolist(),
             "p": ref["p"][::100].tolist()}
    write_json(RESULTS / "reference.json", {
        "p_ambient_pa": ref["p_ambient"],
        "p_core_pa": ref["p_core"],
        "radial_balance_residual_rel": ref["radial_balance_residual_rel"],
        "quadrature_points": ref["quadrature_points"],
        "ambient_over_bulk": ref["ambient_over_bulk"],
        "kink_radius": ref["kink_radius"],
        "citation": ref["citation"],
        "table": table,
    })

    write_json(RESULTS / "ladder_raw.json", {
        "rows": rows, "t_end": t_end, "resolutions": resolutions,
        "environment": environment(),
        "wall_seconds": time.time() - started,
    })
    print(f"[matrix] done in {time.time() - started:.1f}s")
    return 0


# --------------------------------------------------------------------------- #
# Acceptance: the task-mandated verdict schema
# --------------------------------------------------------------------------- #
def _order(fine: float, coarse: float, dx_fine: float, dx_coarse: float):
    if fine > 0.0 and coarse > fine:
        return math.log(coarse / fine) / math.log(dx_coarse / dx_fine)
    return float("nan")


def stage_accept(args) -> int:
    raw = json.loads((RESULTS / "ladder_raw.json").read_text())
    controls = json.loads((RESULTS / "controls.json").read_text())
    refdoc = json.loads((RESULTS / "reference.json").read_text())
    runs = {f"dx{r['dx']:g}.json": r for r in raw["rows"]}
    full = {name: json.loads((RESULTS / name).read_text())
            for name in runs}

    rows = []
    for r in raw["rows"]:
        run = full[f"dx{r['dx']:g}.json"]
        m, i = run["measured"], run["initial"]
        rows.append({
            "dx": r["dx"],
            "particles": r["particles"],
            "steps": r["steps"],
            "spurious_acceleration_pct": i["spurious_acceleration_pct"],
            "spurious_acceleration_L2_over_U2_ro_pct":
                100.0 * i["a_residual_rms"] / i["a_ref"],
            "velocity_error_pct_end": m["velocity_error_pct_end"],
            "profile_error_pct_rms": m["profile_error_pct_rms"],
            "peak_tangential_velocity_at_rc": m["peak_tangential_velocity_at_rc"],
            "u_theta_at_rc": m["u_theta_at_rc"],
            "ambient_pressure_at_ro": m["ambient_pressure_at_ro"],
            "energy_ratio": m["energy_ratio"],
            "equivalent_viscosity": m["equivalent_viscosity"],
            "equivalent_reynolds": m["equivalent_reynolds"],
            "angular_momentum_drift_rel": m["angular_momentum_drift_rel"],
            "linear_momentum_drift_rel": m["linear_momentum_drift_rel"],
            "radial_migration_max_rel_router":
                m["radial_migration_max_rel_router"],
            "density_rms_over_rho0_end": m["density_rms_over_rho0_end"],
            "wall_seconds": r["wall_seconds"],
        })
    for coarse, fine in zip(rows[:-1], rows[1:]):
        fine["observed_order_acceleration"] = _order(
            fine["spurious_acceleration_pct"], coarse["spurious_acceleration_pct"],
            fine["dx"], coarse["dx"])
        fine["observed_order_profile"] = _order(
            fine["profile_error_pct_rms"], coarse["profile_error_pct_rms"],
            fine["dx"], coarse["dx"])
    rows[0]["observed_order_acceleration"] = float("nan")
    rows[0]["observed_order_profile"] = float("nan")

    finest = min(rows, key=lambda r: r["dx"])
    ref_u = float(CASE["params"]["U0"])          # u_theta(r_c) = U0
    ref_p = refdoc["p_ambient_pa"]                # derived in code, never transcribed
    got = {
        "peak_tangential_velocity_at_rc": finest["peak_tangential_velocity_at_rc"],
        "ambient_pressure_at_ro": finest["ambient_pressure_at_ro"],
        "velocity_profile_rms_error_pct_at_t_end":
            finest["profile_error_pct_rms"],
        "spurious_acceleration_L2_over_U2_ro":
            finest["spurious_acceleration_L2_over_U2_ro_pct"] / 100.0,
    }
    ref = {
        "peak_tangential_velocity_at_rc": ref_u,
        "ambient_pressure_at_ro": ref_p,
    }
    rel_error = {
        "peak_tangential_velocity_at_rc":
            abs(got["peak_tangential_velocity_at_rc"] - ref_u) / ref_u,
        "ambient_pressure_at_ro":
            abs(got["ambient_pressure_at_ro"] - ref_p) / ref_p,
        # tolerance quantities are errors themselves (percent): as a fraction
        "velocity_profile_rms_error_pct_at_t_end":
            got["velocity_profile_rms_error_pct_at_t_end"] / 100.0,
        "spurious_acceleration_L2_over_U2_ro":
            got["spurious_acceleration_L2_over_U2_ro"],
    }
    checks = {k: bool(v <= REL_TOL) for k, v in rel_error.items()}
    verdict = "PASS" if all(checks.values()) else "FAIL"

    failed = [k for k, ok in checks.items() if not ok]
    notes = (
        f"Round {ROUND} of BENCH-SPH-GRESHO-VORTEX on the verification-ladder "
        f"WCSPH scheme (semi-implicit Euler, Tait EOS, periodic box). "
        f"Reference values verified in step 0: u_theta(r_c)=U0=1.0 m/s by "
        f"definition; p(r_o)=772.588722 Pa from the closed form "
        f"rho0*U0^2*[1/2+(r_o^2 ln(r_o/r_c)-1.5 r_o^2+2 r_o r_c-r_c^2/2)/"
        f"(r_o-r_c)^2], matching the code's cumulative trapezoid "
        f"(radial-balance residual {refdoc['radial_balance_residual_rel']:.1e}). "
        f"rel_error semantics: |got-ref|/|ref| for the two reference "
        f"quantities; the two tolerance quantities are errors in percent, "
        f"reported as fractions (value_pct/100) and gated at {REL_TOL}. "
        f"Finest rung dx={finest['dx']}, t_end={raw['t_end']}. "
        + ("All four quantities within tolerance." if verdict == "PASS"
           else f"Failed quantities: {', '.join(failed)}. "
                f"Failure mode: the steady rotational equilibrium is not "
                f"preserved -- the velocity profile drifts (profile RMS "
                f"{got['velocity_profile_rms_error_pct_at_t_end']:.1f}% at "
                f"t_end) and the peak tangential velocity decays to "
                f"{got['peak_tangential_velocity_at_rc']:.3f} U0; the t=0 "
                f"spurious acceleration is "
                f"{got['spurious_acceleration_L2_over_U2_ro']*100:.2f}% of "
                f"U^2/r_o. Next step (not this mission): pressure-gradient "
                f"operator / kernel-consistency work on the WCSPH RHS."))

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": CASE["tolerance"],
        "repro_cmd": ("PYTHONPATH=src python benchmarks/SPH-GRESHO-VORTEX/"
                      "run.py --stage matrix && PYTHONPATH=src python "
                      "benchmarks/SPH-GRESHO-VORTEX/run.py --stage accept"),
        "artifacts": [
            "benchmarks/SPH-GRESHO-VORTEX/case.json",
            "benchmarks/SPH-GRESHO-VORTEX/run.py",
            "benchmarks/SPH-GRESHO-VORTEX/results/ladder_raw.json",
            "benchmarks/SPH-GRESHO-VORTEX/results/controls.json",
            "benchmarks/SPH-GRESHO-VORTEX/results/reference.json",
            *[f"benchmarks/SPH-GRESHO-VORTEX/results/{name}" for name in runs],
        ],
        "notes": notes,
        "checks": checks,
        "ladder": rows,
        "controls": controls,
        "environment": raw["environment"],
        "t_end": raw["t_end"],
        "wall_seconds": raw["wall_seconds"],
    }
    write_json(RESULTS / "verdict.json", verdict_doc)
    write_json(RESULTS / "summary.json", {
        "case": "SPH-GRESHO-VORTEX",
        "anchor": CASE["anchor"],
        "rows": rows,
        "verdict": verdict,
        "rel_error": rel_error,
        "tolerance": CASE["tolerance"],
        "environment": raw["environment"],
        "t_end": raw["t_end"],
        "wall_seconds": raw["wall_seconds"],
    })
    print(json.dumps({"verdict": verdict, "rel_error": rel_error,
                      "checks": checks}, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("matrix", "accept"), required=True)
    parser.add_argument("--resolutions",
                        default=",".join(f"{x:g}" for x in RESOLUTIONS))
    parser.add_argument("--t-end", default=f"{T_END:g}")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.stage == "matrix":
        return stage_matrix(args)
    return stage_accept(args)


if __name__ == "__main__":
    raise SystemExit(main())
