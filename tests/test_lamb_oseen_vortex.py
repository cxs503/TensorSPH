#!/usr/bin/env python3
"""Regression tests for BENCH-SPH-LAMB-OSEEN-VORTEX (mission m30121, round 2).

The Lamb-Oseen vortex is an exact unsteady solution of the 2D incompressible
Navier-Stokes equations (vorticity diffusion, no walls):

    u_theta(r, t) = Gamma/(2 pi r) [1 - exp(-r^2/(4 nu (t + t0)))]

with peak tangential velocity ``u_max = 0.6382 Gamma/(4 pi sqrt(nu (t+t0)))``,
core radius ``r_c = 2.2418 sqrt(nu (t+t0))`` and circulation
``Gamma(R,t) = Gamma[1-exp(-R^2/(4 nu (t+t0)))]``.

What is pinned here (solver-independent, so it cannot drift with the solver):

* the **reference side**: the closed form must reproduce the design-sheet
  values, and the numerically maximised peak must agree with the tabulated
  constant 0.6382 (no transcription, two independent routes);
* the **harness side**: the azimuthal-profile estimator must recover the peak
  velocity, the peak radius and the enclosed circulation from the *exact*
  sampled field to better than 1.5 % (this is the guard against the
  noise-dominated estimators of round 1, which reported 10-45 % errors for
  physically correct fields);
* the **verdict side**: the machine verdict must be consistent with its own
  checks (PASS iff every check is inside the tolerance) and must report both
  solver arms, so a rigged or single-arm verdict fails the test.

The solver-side accuracy is reported by the benchmark verdict, not asserted
here.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CASE_DIR = REPO / "benchmarks" / "SPH-LAMB-OSEEN-VORTEX"
CASE_RUN = CASE_DIR / "run.py"
SHIM_RUN = REPO / "benchmarks" / "lamb_oseen_vortex" / "run.py"


def _load():
    spec = importlib.util.spec_from_file_location("lamb_case_run", CASE_RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lamb = _load()


def test_reference_values():
    """The closed-form reference must match the benchmark spec (rounded)."""
    Gamma, nu, r0, t0 = 1.0, 0.01, 0.1, 0.25
    assert abs(lamb.closed_form_umax(0.5, Gamma, nu, t0) - 0.586405) < 1e-4
    assert abs(lamb.closed_form_rc(0.5, nu, t0) - 0.194147) < 1e-4
    assert abs(lamb.closed_form_umax(1.0, Gamma, nu, t0) - 0.454227) < 1e-4
    assert abs(lamb.closed_form_rc(1.0, nu, t0) - 0.250642) < 1e-4
    assert abs(lamb.closed_form_gamma_R(0.5, 0.5, Gamma, nu, t0) - 0.99976) < 1e-4


def test_numerical_maximisation_matches_the_tabulated_constant():
    """Route (ii) must reproduce route (i) without using the tabulated constant."""
    for t in (0.5, 1.0):
        mx = lamb.maximised_umax(t, 1.0, 0.01, 0.25)
        assert abs(mx["u_max"] / lamb.closed_form_umax(t, 1.0, 0.01, 0.25) - 1.0) < 2e-4
        assert abs(mx["r_c"] / lamb.closed_form_rc(t, 0.01, 0.25) - 1.0) < 2e-4
        assert abs(mx["peak_coefficient"] - 0.6382) < 2e-4


def test_exact_periodic_solution_is_close_to_the_unbounded_closed_form():
    """The periodic (image sum) solution must confirm the design-sheet peaks."""
    import torch
    grid, prof = lamb.periodic_image_profile(0.5, 1.0, 0.01, 0.1, 1.0, 0.5, n_images=4)
    k = int(torch.argmax(prof))
    umax_img = float(prof[k])
    assert abs(umax_img / lamb.closed_form_umax(0.5, 1.0, 0.01, 0.25) - 1.0) < 0.02
    # the total circulation around the inscribed circle is *not* Gamma (periodic
    # return flow): this is why the circulation gate uses R = 2 r0
    circ05 = 2.0 * math.pi * 0.5 * float(prof[int(round(0.5 / (0.5 / (len(prof) - 1))))])
    assert circ05 < 0.95


def test_estimator_bias_on_the_exact_sampled_field():
    """The measurement must be accurate on a field the solver did not touch."""
    rows = lamb.measurement_bias(0.05, Gamma=1.0, nu=0.01, r0=0.1, box=1.0,
                                  h_factor=1.3, sample_times=(0.5, 1.0))
    for row in rows:
        assert abs(row["u_max_rel_err_pct"]) < 1.5, row
        assert abs(row["r_c_rel_err_pct"]) < 1.5, row
        assert abs(row["circulation_R0.2_rel_err_pct"]) < 2.0, row


def test_benchmark_runs_end_to_end():
    """The driver must run and write results/verdict JSON with a consistent verdict."""
    out = REPO / "runs" / "lamb_oseen_test"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    proc = subprocess.run(
        [sys.executable, str(CASE_RUN), "--out", str(out), "--dxs", "0.05"],
        capture_output=True, text=True, env=env, timeout=900,
    )
    assert proc.returncode in (0, 1), proc.stderr[-2000:]
    results = json.loads((out / "results.json").read_text())
    verdict = json.loads((out / "verdict.json").read_text())
    assert results["case"] == "SPH-LAMB-OSEEN-VORTEX"
    assert verdict["verdict"] in ("PASS", "FAIL")
    # both arms must be reported, and the verdict must follow from the checks
    assert set(results["arms"]) == {"A_isph_projection", "B_wcspH_tgv_path"}
    assert verdict["secondary_arm"]["arm"] == "B_wcspH_tgv_path"
    checks = verdict["checks"]
    assert checks and all("rel_err_pct" in c and "pass" in c for c in checks)
    assert verdict["verdict"] == ("PASS" if all(c["pass"] for c in checks) else "FAIL")
    sec = verdict["secondary_arm"]["checks"]
    assert verdict["secondary_arm"]["verdict"] == (
        "PASS" if all(c["pass"] for c in sec) else "FAIL")
    # the reference re-derivation must confirm the design sheet
    for entry in results["reference_verification"]["design_sheet"].values():
        assert abs(entry["rel_diff_pct"]) < 0.01, entry


def test_shim_entry_point_forwards():
    """The command published with the design sheet must keep working."""
    out = REPO / "runs" / "lamb_oseen_shim"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO / 'src'}:{REPO}"
    proc = subprocess.run(
        [sys.executable, str(SHIM_RUN), "--out", str(out), "--dxs", "0.05",
         "--arms", "A"],
        capture_output=True, text=True, env=env, timeout=900,
    )
    assert proc.returncode in (0, 1), proc.stderr[-2000:]
    assert (out / "verdict.json").exists()


def test_isph_arm_with_shifting_reproduces_oseen_decay():
    """The ISPH arm (shifting on) must reproduce the Oseen decay within 10 %.

    Regression for m30138: round 2 (m30121) ran the ISPH arm with shifting=0
    and measured u_max at t=1.0 at -15.5 % (effective viscosity 1.15-1.59 x
    the nominal nu).  The differential rotation of the vortex shears the
    particle cloud into an anisotropic spiral; the Fickian shifting of
    Lind et al. (2012) keeps the cloud uniform and brings every gated
    quantity inside the 10 % gate.  With shifting=0 this test fails
    (u_max at t=1.0 is -16.7 %); with the default shifting=1.0 it passes.
    """
    run = lamb.run_arm_a(0.05, Gamma=1.0, nu=0.01, r0=0.1, box=1.0,
                         rho0=1000.0, t_end=1.0, sample_times=(0.5, 1.0),
                         courant=0.1, h_factor=1.3, shifting=1.0)
    assert run["shifting"] == 1.0
    for tk in ("0.5000", "1.0000"):
        s = run["samples"][tk]
        assert abs(s["u_max"] / s["u_max_ref"] - 1.0) < 0.10, (tk, s["u_max"])
        assert abs(s["r_c"] / s["r_c_ref"] - 1.0) < 0.10, (tk, s["r_c"])
        assert abs(s["circulation"]["R0.20"] / s["circulation_R0.2_ref"] - 1.0) < 0.10
