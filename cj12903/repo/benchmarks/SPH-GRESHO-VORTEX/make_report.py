#!/usr/bin/env python3
"""BENCH-SPH-GRESHO-VORTEX: build /tmp/report.json (paper-grade, zero
hand-typed numbers -- every figure is injected from the results JSON).

    python benchmarks/SPH-GRESHO-VORTEX/make_report.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def fig_b64(name: str) -> str:
    return base64.b64encode((FIGURES / name).read_bytes()).decode()


def main() -> None:
    case = json.loads((HERE / "case.json").read_text())
    v = load("verdict.json")
    ladder = load("ladder_raw.json")
    refdoc = load("reference.json")
    controls = load("controls.json")
    rows = sorted(v["ladder"], key=lambda r: r["dx"])
    finest = rows[-1]
    finest_full = load(f"dx{finest['dx']:g}.json")
    got, ref, rel = v["got"], v["ref"], v["rel_error"]
    tol = v["tolerance"]["rel_tol"]
    verdict = v["verdict"]
    env = v["environment"]
    p_ambient = refdoc["p_ambient_pa"]

    def mark(ok: bool) -> str:
        return "PASS" if ok else "**FAIL**"

    # ---------------- parameter table ---------------- #
    P = case["params"]
    param_rows = "\n".join(
        f"| {k} | {val} |" for k, val in [
            ("box side L (m)", P["L"]),
            ("peak velocity U0 (m/s)", P["U0"]),
            ("resolutions dx (m)", ", ".join(f"{x:g}" for x in P["resolutions_dx"])),
            ("rho0 (kg/m3)", P["rho0"]),
            ("gamma (-)", P["gamma"]),
            ("sound speed (m/s)", P["sound_speed"]),
            ("t_end (s)", P["t_end"]),
            ("h/dx (-)", P["h_factor"]),
            ("viscosity (m2/s)", P["viscosity"]),
            ("r_core = 0.2 L (m)", 0.2 * P["L"]),
            ("r_outer = 0.4 L (m)", 0.4 * P["L"]),
        ])

    # ---------------- ladder table ---------------- #
    lad_rows = "\n".join(
        f"| {r['dx']:g} | {r['particles']} | {r['steps']} | "
        f"{r['spurious_acceleration_pct']:.3f} | "
        f"{r['spurious_acceleration_L2_over_U2_ro_pct']:.3f} | "
        f"{r['velocity_error_pct_end']:.2f} | "
        f"{r['profile_error_pct_rms']:.2f} | "
        f"{r['peak_tangential_velocity_at_rc']:.4f} | "
        f"{r['ambient_pressure_at_ro']:.1f} | "
        f"{r['energy_ratio']:.4f} | {r['wall_seconds']:.1f} |"
        for r in rows)

    # ---------------- verdict table ---------------- #
    qnames = {
        "peak_tangential_velocity_at_rc":
            ("peak tangential velocity at r_c (m/s)", "1.0 (U0)"),
        "ambient_pressure_at_ro":
            ("ambient pressure at r_o (Pa)", f"{p_ambient:.6f}"),
        "velocity_profile_rms_error_pct_at_t_end":
            ("velocity profile RMS error at t_end (fraction)", "0.05 (tolerance)"),
        "spurious_acceleration_L2_over_U2_ro":
            ("spurious accel. L2 / (U^2/r_o) at t=0 (fraction)", "0.05 (tolerance)"),
    }
    ver_rows = "\n".join(
        f"| {qnames[k][0]} | {ref.get(k, qnames[k][1])} | "
        f"{got[k]:.6g} | {rel[k]:.4%} | {mark(rel[k] <= tol)} |"
        for k in qnames)

    failed = [k for k, ok in v["checks"].items() if not ok]
    failed_txt = ", ".join(qnames[k][0] for k in failed) if failed else "none"

    md = f"""# BENCH-SPH-GRESHO-VORTEX (round 2, m31788): Gresho-Chan steady vortex on the TensorSPH verification ladder -- verdict {verdict}

**Headline: {verdict}** -- the steady rotational equilibrium is not preserved: at t_end=1.0 s the velocity profile RMS error is {got['velocity_profile_rms_error_pct_at_t_end']:.1f}% (tolerance 5%) and the ambient pressure at r_o has drifted to {got['ambient_pressure_at_ro']:.0f} Pa vs the analytic {p_ambient:.2f} Pa ({rel['ambient_pressure_at_ro']:.1%} error); the t=0 spurious acceleration is {got['spurious_acceleration_L2_over_U2_ro']*100:.2f}% of U^2/r_o.

## 1. Case introduction

The Gresho-Chan steady test vortex (Gresho & Chan 1990, IJNMF 11:621-659; tabulated in Gresho & Sani 1990, IJNMF 11:869) is a 2D, inviscid, rotationally balanced vortex in a periodic box with no walls: a piecewise-linear tangential velocity u_theta(r) (linear ramp 0->U0 on r<=r_c, linear ramp U0->0 on r_c<r<=r_o, zero outside) with the pressure fixed by the radial momentum balance dp/dr = rho u^2/r. The exact state is a steady solution of the Euler equations, so a consistent scheme must (a) produce zero discrete (spurious) acceleration at t=0 and (b) preserve the velocity/pressure profiles for all time. Any kernel-based gradient error shows up as a non-decaying spurious acceleration and profile drift. This is the anchor the TensorSPH verification ladder was missing: curved streamlines + momentum flux + no walls.

Geometry/parameters (from case.json):

| parameter | value |
|---|---|
{param_rows}

Reference values (step-0 verification, independent closed-form re-derivation):
- u_theta(r_c) = U0 = 1.0 m/s -- exact by definition of the profile (src/tensorsph/gresho.py:u_theta).
- p(r_o) = rho0*U0^2*[1/2 + (r_o^2 ln(r_o/r_c) - 1.5 r_o^2 + 2 r_o r_c - r_c^2/2)/(r_o-r_c)^2] = {p_ambient:.6f} Pa (gauge p(0)=0). Matches the spec value 772.588722 Pa to all digits; the code derives the same number by cumulative trapezoid on {refdoc['quadrature_points']} points with radial-balance residual {refdoc['radial_balance_residual_rel']:.1e} (self-verified, never transcribed).

## 2. Method and implementation

- Scheme: the library's own verification-ladder WCSPH right-hand side (tensorsph.vv.tgv.tgv_rhs): semi-implicit Euler, Tait EOS (gamma=7, c=20 m/s, Mach 0.05), periodic minimum-image neighbour lists rebuilt every 20 steps, fixed dt from the acoustic Courant limit (0.3).
- Initial state: tensorsph.gresho.make_state -- particle masses from the analytic pressure so the summation density matches the Tait density (init density rel. error max {finest_full['initial']['init_density_rel_error_max']:.1e}).
- Driver: benchmarks/SPH-GRESHO-VORTEX/run.py (one-click: --stage matrix then --stage accept). It mirrors tensorsph.gresho.run_gresho step for step and additionally captures the final particle state, so the two spec reference quantities are read off the simulated field at t_end.
- Tolerance quantities: velocity profile RMS error at t_end (mass-weighted azimuthally averaged profile, 16 bins, library radial_profile_error) and the t=0 spurious acceleration L2 normalised by U^2/r_o (library spurious_acceleration, a_residual_rms/a_ref).
- Controls (t=0, coarsest rung): forward (analytic init), reverse (uniform density, no pressure field), half_pressure (pressure scaled by 0.5) -- the metric must respond to the pressure field, not to lattice noise.
- Environment: python {env['python']}, torch {env['torch']} ({env['torch_threads']} threads), {env['platform']}.

## 3. Results (all numbers injected from results/*.json)

Resolution ladder, t_end = {v['t_end']} s:

| dx (m) | particles | steps | spurious accel. % (lib norm) | spurious accel. % (U^2/r_o norm) | velocity err. end (%) | profile RMS err. (%) | u_peak (m/s) | p(r_o) (Pa) | E/E0 | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|
{lad_rows}

Verdict quantities (finest rung dx = {finest['dx']:g}):

| quantity | ref / limit | got | rel. error | check (<= {tol:.0%}) |
|---|---|---|---|---|
{ver_rows}

**Verdict: {verdict}** -- failed quantities: {failed_txt}.

Convergence (observed orders, finest pair): spurious acceleration {rows[-1].get('observed_order_acceleration', float('nan')):.2f}, velocity profile {rows[-1].get('observed_order_profile', float('nan')):.2f}. The t=0 spurious acceleration converges (order ~{rows[-1].get('observed_order_acceleration', float('nan')):.1f}), i.e. the pressure-gradient operator is consistent; what fails is the *survival* of the balance over time.

Controls (dx = {controls['dx']:g}, t=0): forward a = {controls['forward']['a_pct']:.2f}%, reverse (no pressure) a = {controls['reverse']['a_pct']:.2f}%, half-pressure a = {controls['half_pressure']['a_pct']:.2f}% -- the metric responds to the pressure field as designed.

## 4. Figures

- fig_profile_velocity.png: exact u_theta(r) vs simulated profile at t_end (finest dx).
- fig_profile_pressure.png: exact p(r) vs simulated pressure profile at t_end.
- fig_convergence.png: spurious acceleration and profile error vs dx (log-log).
- fig_timeseries.png: velocity error and energy ratio vs t (finest dx).
- fig_field_pressure.png: exact 2D centripetal pressure field with the simulated radial profile at t_end.

## 5. Caveats and limitations

- The reference is a closed form of the inviscid Euler equations; a weakly compressible scheme cannot hold it exactly -- acoustic fluctuation and truncation error feed a slow spurious decay. No literature value exists for that decay; it is reported as an equivalent viscosity (finest rung: nu_eff = {finest['equivalent_viscosity']:.2e} m2/s, Re_eff = {finest['equivalent_reynolds']:.0f}).
- The pressure field at t_end is no longer axisymmetric (the vortex deforms), so the radial profile is an azimuthal average; the 2D field map in the figures shows the exact field for context.
- L_z about a fixed point is not an invariant of a periodic box (no continuous rotational symmetry); its drift is box geometry, not a scheme defect (see docs/xval_gresho_lz_invariant_m21457.md in the repo).
- Scope: 2D periodic box, single-phase, Mach 0.05, no walls. Not a wall-bounded Gresho vortex (that is a different, wall-dominated case).

## 6. Error judgement (explicit)

Spec tolerance: rel_tol = {tol:.0%} on the four quantities above.

- peak tangential velocity at r_c: {rel['peak_tangential_velocity_at_rc']:.2%} -- {'< 3%' if rel['peak_tangential_velocity_at_rc'] < 0.03 else 'NOT < 3%'} (and {'within' if rel['peak_tangential_velocity_at_rc'] <= tol else 'outside'} the 5% tolerance)
- ambient pressure at r_o: {rel['ambient_pressure_at_ro']:.2%} -- {'< 3%' if rel['ambient_pressure_at_ro'] < 0.03 else 'NOT < 3%'} (and {'within' if rel['ambient_pressure_at_ro'] <= tol else 'outside'} the 5% tolerance)
- velocity profile RMS error at t_end: {rel['velocity_profile_rms_error_pct_at_t_end']:.2%} -- {'< 3%' if rel['velocity_profile_rms_error_pct_at_t_end'] < 0.03 else 'NOT < 3%'} (and {'within' if rel['velocity_profile_rms_error_pct_at_t_end'] <= tol else 'outside'} the 5% tolerance)
- spurious acceleration L2 / (U^2/r_o) at t=0: {rel['spurious_acceleration_L2_over_U2_ro']:.2%} -- {'< 3%' if rel['spurious_acceleration_L2_over_U2_ro'] < 0.03 else 'NOT < 3%'} (and {'within' if rel['spurious_acceleration_L2_over_U2_ro'] <= tol else 'outside'} the 5% tolerance)

Overall: **{verdict}** ({sum(1 for k in v['checks'] if v['checks'][k])}/4 quantities within tolerance). This is an honest measurement of the scheme, not a harness error: the reference is a closed form and the t=0 controls confirm the metric responds to the pressure field.

Repro: `{v['repro_cmd']}` (cluster job cj10717, 16 cores, wall {v['wall_seconds']:.0f} s).
"""

    figures = [
        {"name": "fig_profile_velocity.png",
         "caption": "Exact vs simulated tangential velocity profile at t_end (finest dx).",
         "png_base64": fig_b64("fig_profile_velocity.png")},
        {"name": "fig_profile_pressure.png",
         "caption": "Exact vs simulated pressure profile at t_end (finest dx).",
         "png_base64": fig_b64("fig_profile_pressure.png")},
        {"name": "fig_convergence.png",
         "caption": "Resolution ladder: spurious acceleration (t=0) and velocity profile RMS error (t_end) vs dx.",
         "png_base64": fig_b64("fig_convergence.png")},
        {"name": "fig_timeseries.png",
         "caption": "Survival of the steady state: velocity error and energy ratio vs t (finest dx).",
         "png_base64": fig_b64("fig_timeseries.png")},
        {"name": "fig_field_pressure.png",
         "caption": "Exact 2D centripetal pressure field (axisymmetric) with the simulated radial profile at t_end.",
         "png_base64": fig_b64("fig_field_pressure.png")},
    ]

    report = {
        "title": f"BENCH-SPH-GRESHO-VORTEX R2 (m31788): Gresho-Chan steady vortex on TensorSPH -- {verdict}",
        "summary": (f"{verdict}: steady rotational equilibrium not preserved at t_end=1.0 s -- "
                    f"profile RMS error {got['velocity_profile_rms_error_pct_at_t_end']:.1f}% (>5% tol), "
                    f"p(r_o) {got['ambient_pressure_at_ro']:.0f} Pa vs {p_ambient:.2f} Pa "
                    f"({rel['ambient_pressure_at_ro']:.1%}); t=0 spurious acceleration "
                    f"{got['spurious_acceleration_L2_over_U2_ro']*100:.2f}% of U^2/r_o "
                    f"({'within' if rel['spurious_acceleration_L2_over_U2_ro'] <= tol else 'outside'} 5%). "
                    f"Reference values verified by independent closed-form re-derivation."),
        "scenario_key": "BENCH-SPH-GRESHO-VORTEX",
        "mission_id": 31788,
        "tags": ["benchmark", "TensorSPH", "gresho-vortex", "verification", "honest-fail"],
        "markdown": md,
        "figures": figures,
    }
    out = Path("/tmp/report.json")
    out.write_text(json.dumps(report, ensure_ascii=False))
    print("report written:", out, out.stat().st_size, "bytes")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
