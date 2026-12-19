#!/usr/bin/env python3
"""Quantitative error-source diagnostics for the step-5 Taylor–Green repair."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorsph.threed import (  # noqa: E402
    calibrated_particle_mass,
    cubic_lattice,
    periodic_pairs,
    run_taylor_green_3d,
)
from tensorsph.threed.neighbors3 import brute_force_pairs_min_image  # noqa: E402
from tensorsph.threed.operators3 import laplacian_of_field, summation_density  # noqa: E402
from tensorsph.threed.taylor_green import taylor_green_velocity  # noqa: E402

OUT = REPO / "artifacts" / "SPH-TAYLOR-GREEN-3D" / "step5"
BOX = 2.0 * math.pi


def _operator_row(n: int, h_factor: float, order: int) -> dict:
    dx = BOX / n
    h = h_factor * dx
    pos = cubic_lattice((n, n, n), dx)
    mass = torch.full(
        (len(pos),), calibrated_particle_mass(dx, h, 1000.0), dtype=torch.float64
    )
    pairs = periodic_pairs(pos, BOX, 2.0 * h * 1.25)
    vel = taylor_green_velocity(pos)[:, 0]
    lap = laplacian_of_field(
        pos, vel, mass / 1000.0, h, pairs, BOX,
        renormalise=True, order=order,
    )
    exact = -3.0 * vel
    eigenvalue = float((vel * lap).sum() / (vel * vel).sum())
    return {
        "n": n,
        "h_over_dx": h_factor,
        "viscous_order": order,
        "pairs": len(pairs),
        "effective_eigenvalue": eigenvalue,
        "decay_rate": -eigenvalue / 3.0 * 0.01,
        "rel_error_vs_3nu": -eigenvalue / 3.0 - 1.0,
        "l2_rel_error_vs_minus_3u": float(
            torch.linalg.vector_norm(lap - exact) / torch.linalg.vector_norm(exact)
        ),
    }


def _fit(times, amplitudes):
    t = times[1:]
    a = amplitudes[1:]
    mean_t = sum(t) / len(t)
    loga = [math.log(v) for v in a]
    mean_log = sum(loga) / len(loga)
    return -sum((x - mean_t) * (y - mean_log) for x, y in zip(t, loga)) / sum(
        (x - mean_t) ** 2 for x in t
    )


def main() -> int:
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)

    # Periodic neighbour search and density calibration on the historical path.
    n = 16
    dx = BOX / n
    h = 1.3 * dx
    pos = cubic_lattice((n, n, n), dx)
    mass = torch.full(
        (len(pos),), calibrated_particle_mass(dx, h, 1000.0), dtype=torch.float64
    )
    pairs = periodic_pairs(pos, BOX, 2.0 * h * 1.25)
    brute = brute_force_pairs_min_image(pos, BOX, 2.0 * h * 1.25)
    rho = summation_density(pos, mass, h, pairs, BOX)

    # Candidate-array size before the distance filter: the old all-at-once
    # expansion versus the new 4096-source chunks.
    n64 = 64
    dx64 = BOX / n64
    h64 = 1.3 * dx64
    cutoff64 = 2.0 * h64 * 1.25
    ncell64 = math.floor(BOX / cutoff64)
    occupancy64 = n64 ** 3 / ncell64 ** 3
    memory = {
        "n": n64,
        "h_over_dx": 1.3,
        "cells_per_axis": ncell64,
        "mean_particles_per_cell": occupancy64,
        "all_at_once_candidate_pairs": 27 * n64 ** 3 * occupancy64,
        "chunk_candidate_pairs": 27 * 4096 * occupancy64,
        "chunk_size": 4096,
    }

    dt_rows = []
    for dt in (0.02, 0.01, 0.005):
        result = run_taylor_green_3d(
            n=16, h_factor=1.2, t_end=0.2, dt=dt, sample_every=1,
            incompressible_density=True, advect_particles=False,
            viscous_order=4,
        )
        dt_rows.append({
            "dt": dt,
            "steps": result.steps,
            "rate": result.fit_rate,
            "rel_error": result.rate_error,
        })

    fit_rows = {}
    for rung in (16, 32, 64):
        path = OUT / f"ladder-n{rung}.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        times = payload["series"]["times"]
        amplitudes = payload["series"]["amplitudes"]
        half = len(times) // 2
        fit_rows[str(rung)] = {
            "full_interval": _fit(times, amplitudes),
            "late_half_interval": _fit(times[half:], amplitudes[half:]),
            "two_point": -(math.log(amplitudes[-1]) - math.log(amplitudes[1]))
            / (times[-1] - times[1]),
            "fit_residual_rms": payload["fit"]["fit_residual_rms"],
        }

    historical_path = (REPO / "benchmarks" / "SPH-TAYLOR-GREEN-3D"
                       / "historical-wcsph-step5.json")
    historical = json.loads(historical_path.read_text())
    diagnostics = {
        "neighbour_search": {
            "n": n,
            "h_over_dx": 1.3,
            "fast_pairs": len(pairs),
            "brute_pairs": len(brute),
            "pair_sets_equal": torch.equal(pairs, brute),
        },
        "density_summation": {
            "n": n,
            "h_over_dx": 1.3,
            "rho_min": float(rho.min()),
            "rho_max": float(rho.max()),
            "rho0": 1000.0,
        },
        "viscous_operator": [
            _operator_row(16, 1.3, 2),
            _operator_row(16, 1.3, 4),
            _operator_row(16, 1.2, 4),
            _operator_row(32, 1.2, 4),
            _operator_row(64, 1.2, 4),
        ],
        "neighbour_memory": memory,
        "time_step_refinement": dt_rows,
        "fit_window": fit_rows,
        "historical_wcsph": {
            "ladder_n16_rate": historical["ladder"][0]["measured_decay_rate"],
            "ladder_n32_rate": historical["ladder"][1]["measured_decay_rate"],
            "nu0_control_rate": historical["nu0_control_rate"],
            "reference_rate": historical["reference_rate"],
        },
    }
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps({
        "neighbour_sets_equal": diagnostics["neighbour_search"]["pair_sets_equal"],
        "density_range": [diagnostics["density_summation"]["rho_min"],
                          diagnostics["density_summation"]["rho_max"]],
        "operator_rows": len(diagnostics["viscous_operator"]),
        "dt_rows": len(dt_rows),
        "fit_rungs": sorted(fit_rows),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
