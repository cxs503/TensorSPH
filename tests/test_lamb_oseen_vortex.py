#!/usr/bin/env python3
"""Regression test for BENCH-SPH-LAMB-OSEEN-VORTEX (m30055).

The Lamb-Oseen vortex is an exact unsteady solution of the 2D incompressible
Navier-Stokes equations (vorticity diffusion, no walls):

    u_theta(r, t) = Gamma/(2 pi r) [1 - exp(-r^2/(4 nu (t + t0)))]

with peak tangential velocity ``u_max = 0.6382 Gamma/(4 pi sqrt(nu (t+t0)))``,
core radius ``r_c = 2.2418 sqrt(nu (t+t0))`` and conserved total circulation
``Gamma``.

This test pins the *reference side* of the benchmark (the closed-form values
must be computed correctly, independently of the solver) and the *harness side*
(the benchmark driver must run end-to-end and write ``results.json`` /
``verdict.json``).  The solver-side accuracy is reported by the benchmark
verdict, not asserted here: the single Oseen vortex is not a periodic field, so
the periodic-cell SPH solution degrades the circulation at the box boundary
(measured, see ``benchmarks/lamb_oseen_vortex/run.py``).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks" / "lamb_oseen_vortex" / "run.py"


def oseen_u_max(Gamma: float, nu: float, t: float, t0: float) -> float:
    return 0.6382 * Gamma / (4.0 * math.pi * math.sqrt(nu * (t + t0)))


def oseen_r_c(Gamma: float, nu: float, t: float, t0: float) -> float:
    return 2.2418 * math.sqrt(nu * (t + t0))


def oseen_gamma_R(Gamma: float, nu: float, t: float, t0: float, R: float) -> float:
    return Gamma * (1.0 - math.exp(-R * R / (4.0 * nu * (t + t0))))


def test_reference_values():
    """The closed-form reference must match the benchmark spec (rounded)."""
    Gamma, nu, r0, t0 = 1.0, 0.01, 0.1, 0.25
    # t = 0.5 s (spec values are rounded to 6 dp; tolerance 1e-4)
    assert abs(oseen_u_max(Gamma, nu, 0.5, t0) - 0.586405) < 1e-4
    assert abs(oseen_r_c(Gamma, nu, 0.5, t0) - 0.194147) < 1e-4
    # t = 1.0 s
    assert abs(oseen_u_max(Gamma, nu, 1.0, t0) - 0.454227) < 1e-4
    assert abs(oseen_r_c(Gamma, nu, 1.0, t0) - 0.250642) < 1e-4
    # the discrete circulation check at R=0.5 is Gamma[1-exp(-R^2/(4 nu t))]
    # (the Gaussian tail makes it 0.99976, not exactly 1.0)
    assert abs(oseen_gamma_R(Gamma, nu, 0.5, t0, 0.5) - 0.99976) < 1e-4


def test_benchmark_runs_end_to_end():
    """The benchmark driver must run and write results/verdict JSON."""
    out = REPO / "runs" / "lamb_oseen_test"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    proc = subprocess.run(
        [sys.executable, str(BENCH), "--out", str(out), "--dxs", "0.05"],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert proc.returncode in (0, 1), proc.stderr[-2000:]
    results = json.loads((out / "results.json").read_text())
    verdict = json.loads((out / "verdict.json").read_text())
    assert results["case"] == "SPH-LAMB-OSEEN-VORTEX"
    assert verdict["verdict"] in ("PASS", "FAIL")
    # the u_max decay law is the gated quantity: it must be within 10 %
    for m in results["runs"][0]["measured"]:
        assert abs(m["u_max_err_pct"]) <= 10.0, m
