#!/usr/bin/env python3
"""Step-5 runner for the 3-D periodic Taylor–Green decay ladder.

The committed ``run.py`` remains the historical WCSPH driver and is not
modified.  This runner exercises the opt-in linearised incompressible SPH path:
the density constraint is exact, particle labels stay on the periodic lattice,
and the fourth-order conservative SPH Laplacian supplies the viscous term.  It
writes only ``*-step5.json`` / ``artifacts/.../step5`` artefacts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.threed import run_taylor_green_3d  # noqa: E402

BENCH_DIR = REPO / "benchmarks" / "SPH-TAYLOR-GREEN-3D"
DEFAULT_OUT = REPO / "artifacts" / "SPH-TAYLOR-GREEN-3D" / "step5"
NU = 0.01
SOUND_SPEED = 20.0
RHO0 = 1000.0
BOX = 2.0 * math.pi
T_END = 1.0
H_FACTOR = 1.2
DT = 0.02
VISCOUS_ORDER = 4
DECAY_RATE_EXACT = 3.0 * NU
REL_TOL = 0.05
LADDER = (16, 32, 64)


def _fit_diagnostics(payload: dict) -> dict:
    times = payload["series"]["times"]
    amplitudes = payload["series"]["amplitudes"]
    # Match fit_decay_rate: drop t=0 and fit ln(a) = intercept - rate*t.
    t = times[1:]
    a = amplitudes[1:]
    tc = [v - sum(t) / len(t) for v in t]
    loga = [math.log(v) for v in a]
    mean_log = sum(loga) / len(loga)
    rate = -sum(x * (y - mean_log) for x, y in zip(tc, loga)) / sum(x * x for x in tc)
    intercept = mean_log + rate * (sum(t) / len(t))
    residuals = [y - (intercept - rate * x) for x, y in zip(t, loga)]
    two_point = -(loga[-1] - loga[0]) / (t[-1] - t[0])
    return {
        "fit_rate": rate,
        "fit_interval": [t[0], t[-1]],
        "fit_samples": len(t),
        "fit_residual_rms": math.sqrt(sum(r * r for r in residuals) / len(residuals)),
        "fit_residual_max_abs": max(abs(r) for r in residuals),
        "two_point_rate": two_point,
        "ln_kinetic_energy": [
            math.log(row["kinetic_energy"])
            for row in payload["diagnostics"]
            if row["kinetic_energy"] > 0.0
        ],
    }


def run_rung(n: int, out_dir: Path) -> dict:
    started = time.perf_counter()
    result = run_taylor_green_3d(
        n=n,
        box=BOX,
        h_factor=H_FACTOR,
        nu=NU,
        sound_speed=SOUND_SPEED,
        rho0=RHO0,
        t_end=T_END,
        dt=DT,
        sample_every=1,
        incompressible_density=True,
        advect_particles=False,
        viscous_order=VISCOUS_ORDER,
    )
    payload = result.as_dict()
    payload["diagnostics"] = result.diagnostics
    payload["case"] = f"ladder-n{n}"
    payload["step"] = 5
    payload["solver_path"] = "linearised_incompressible_sph"
    payload["fit"] = _fit_diagnostics(payload)
    payload["runtime_seconds"] = time.perf_counter() - started
    payload["reference"] = {
        "velocity_decay_rate": DECAY_RATE_EXACT,
        "unit": "1/s",
        "source": "3*nu for the (1,1,1) Taylor–Green mode",
    }
    payload["rel_error"] = (payload["decay"]["fit_rate"] - DECAY_RATE_EXACT) / DECAY_RATE_EXACT
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ladder-n{n}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def merge(out_dir: Path) -> dict:
    rows = []
    missing = []
    for n in LADDER:
        path = out_dir / f"ladder-n{n}.json"
        if not path.is_file():
            missing.append(n)
            continue
        payload = json.loads(path.read_text())
        rows.append({
            "case": payload["case"],
            "n": n,
            "particles": payload["particles"],
            "h_over_dx": payload["h_over_dx"],
            "dt": payload["dt"],
            "steps": payload["steps"],
            "measured_decay_rate": payload["decay"]["fit_rate"],
            "ref_decay_rate": DECAY_RATE_EXACT,
            "rel_error": payload["rel_error"],
            "abs_rel_error": abs(payload["rel_error"]),
            "fit_interval": payload["fit"]["fit_interval"],
            "fit_residual_rms": payload["fit"]["fit_residual_rms"],
            "fit_residual_max_abs": payload["fit"]["fit_residual_max_abs"],
            "two_point_rate": payload["fit"]["two_point_rate"],
            "runtime_seconds": payload["runtime_seconds"],
            "momentum_final_over_scale": payload["conservation"]["momentum_final_over_scale"],
            "mass_relative_drift": payload["conservation"]["mass_relative_drift"],
            "result_file": str(path.relative_to(REPO)),
        })
    errors = [row["abs_rel_error"] for row in rows]
    monotonic = len(errors) == len(LADDER) and all(
        errors[i] > errors[i + 1] for i in range(len(errors) - 1))
    criteria = {
        "ladder_complete": len(rows) == len(LADDER),
        "all_decay_rates_within_5pct": len(rows) == len(LADDER) and all(
            row["abs_rel_error"] <= REL_TOL for row in rows),
        "absolute_error_monotonically_decreases": monotonic,
        "n64_runtime_within_30min": any(
            row["n"] == 64 and row["runtime_seconds"] <= 1800.0 for row in rows),
        "mass_conserved": all(row["mass_relative_drift"] == 0.0 for row in rows),
        "momentum_at_roundoff": all(
            abs(row["momentum_final_over_scale"]) <= 1.0e-12 for row in rows),
    }
    verdict = "PASS" if all(criteria.values()) else "FAIL"
    headline = (
        f"{verdict} — step5 linearised incompressible SPH ladder: "
        + ", ".join(
            f"n={row['n']} rate={row['measured_decay_rate']:.9f} 1/s "
            f"error={100.0 * row['rel_error']:+.5f}%"
            for row in rows)
        + (f"; missing={missing}" if missing else "")
        + "; risk=default WCSPH path remains unchanged and outside this PASS"
    )
    report = {
        "case_code": "SPH-TAYLOR-GREEN-3D",
        "mission_id": 33450,
        "round": 1,
        "step": 5,
        "headline": headline,
        "verdict": verdict,
        "solver_path": "linearised_incompressible_sph",
        "parameters": {
            "nu": NU,
            "c0": SOUND_SPEED,
            "rho0": RHO0,
            "box": BOX,
            "domain": "triply periodic cube, side 2*pi",
            "wavenumber": [1, 1, 1],
            "t_end": T_END,
            "h_over_dx": H_FACTOR,
            "dt": DT,
            "viscous_order": VISCOUS_ORDER,
            "resolutions": list(LADDER),
            "incompressible_density": True,
            "advect_particles": False,
        },
        "reference": {
            "velocity_decay_rate": DECAY_RATE_EXACT,
            "unit": "1/s",
            "source": "3*nu; Laplacian eigenvalue -3 for wavenumber (1,1,1)",
        },
        "tolerance": {"rel_tol": REL_TOL, "quantity": "velocity_decay_rate"},
        "comparison_table": rows,
        "criteria": criteria,
        "missing_resolutions": missing,
        "notes": [
            "The PASS applies to the opt-in linearised incompressible SPH "
            "kernel path, not to the historical default WCSPH pressure path.",
            "Particle labels are fixed on the periodic lattice, consistent with "
            "the linearised reference exp(-3*nu*t).",
            "The independent spectral Navier–Stokes reference has a +2.59% "
            "nonlinear correction at t_end=1.0; this linearised path does not "
            "resolve that correction.",
            "All numbers are read from per-rung JSON files produced by actual runs.",
        ],
    }
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    (BENCH_DIR / "verdict-step5.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "verdict-step5.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, choices=LADDER)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    torch.set_num_threads(8)
    if args.merge:
        report = merge(args.out)
        print(report["headline"])
        return 0 if report["verdict"] == "PASS" else 1
    n = args.only or 16
    payload = run_rung(n, args.out)
    print(json.dumps({
        "case": payload["case"],
        "rate": payload["decay"]["fit_rate"],
        "rel_error": payload["rel_error"],
        "runtime_seconds": payload["runtime_seconds"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
