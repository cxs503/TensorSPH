#!/usr/bin/env python3
"""m2556 backfill probe -- read-only verification of the mission-2556 deliverable.

Mission m2556 (TensorSPH, 2026-11-03) claimed:

    "Fixed two bugs in benchmarks/capillary_wave/run.py that prevented the
     capillary wave benchmark from running"
    checks: "Import test: stable_dt(cfg)=8.13e-05s PASS; Test suite: 15/15 PASS;
             Full benchmark: NOT RUN (budget)"
    delivery: benchmarks/capillary_wave/run.py + docs/benchmark_capillary_wave_fix.md
    evidence: branch=null, head_commit=null, git_status="" (never committed)

The m2556 work tree is gone and the fix is not in git history, so this probe
re-derives the two defect classes on the CURRENT head, without touching any
business code (no file under src/ or benchmarks/ is modified).

Probe steps
  P1  run benchmarks/capillary_wave/run.py --quick as shipped -> capture exit code
      and the exception (does the benchmark run at all on head?)
  P2  compute the m2556 import-test number: stable_dt(cfg) for the benchmark's
      own Config (claim: 8.13e-05 s)
  P3  shim ONLY the missing time-step API in-memory (Config.dt_from_courant ->
      stable_dt), then run the shipped harness -> what happens next?
  P4  localise the second defect: feed the harness' own find_period() with
      (a) the amplitude series produced by the shipped track_amplitude(), and
      (b) a signed sinusoid of the same period -> does the period estimator work?

Everything is written to stdout as JSON (and optionally --json-out) so the
report numbers can be injected without hand copying.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from tensorsph.droplet_impact import Config, stable_dt  # noqa: E402

RUN_PY = ROOT / "benchmarks" / "capillary_wave" / "run.py"


def load_run_module():
    spec = importlib.util.spec_from_file_location("cw_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def benchmark_config(seconds: float) -> Config:
    """Rebuild the Config exactly as benchmarks/capillary_wave/run.py main() does."""
    cfg = Config(
        dx=0.005,
        pool_width=0.2,          # = wavelength
        pool_depth=0.3,
        sound_speed=20.0,
        gamma=7.0,
        gravity=0.0,
        viscosity=0.0,
        density_diffusion=0.0,
        surface_tension_coefficient=0.072,
        device="cpu",
        boundary="clamp",
        adaptive_dt=True,
        max_courant=0.25,
    )
    cfg.steps = int(round(seconds / stable_dt(cfg)))
    cfg.output_every = max(1, cfg.steps // 50)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.2,
                    help="simulated time for the shimmed harness (quick mode)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    res: dict = {
        "probe": "m2556_backfill",
        "head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                               capture_output=True, text=True).stdout.strip(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
    }

    # ---- P1: the benchmark exactly as shipped --------------------------------
    p1 = subprocess.run([sys.executable, str(RUN_PY), "--quick"],
                        capture_output=True, text=True, cwd=str(ROOT),
                        env={**__import__("os").environ,
                             "PYTHONPATH": str(ROOT / "src"),
                             "OMP_NUM_THREADS": "4"})
    tail = (p1.stderr or p1.stdout).strip().splitlines()
    res["P1_benchmark_as_shipped"] = {
        "returncode": p1.returncode,
        "last_lines": tail[-6:],
        "produced_frequency_error": False,
    }

    # ---- P2: the claimed import-test number ----------------------------------
    cfg = benchmark_config(args.seconds)
    dt_claim = stable_dt(cfg)
    res["P2_import_test_number"] = {
        "stable_dt_s": dt_claim,
        "claim_s": 8.13e-05,
        "rel_diff": abs(dt_claim - 8.13e-05) / 8.13e-05,
        "steps_for_seconds": cfg.steps,
        "output_every": cfg.output_every,
        "n_grid_points": int(0.2 / 0.005) * int(0.3 / 0.005),
    }

    # ---- P3: shim the missing API in-memory, run the shipped harness --------
    cw = load_run_module()
    if not hasattr(Config, "dt_from_courant"):
        Config.dt_from_courant = lambda self: stable_dt(self)  # type: ignore[attr-defined]
    cfg.dt = stable_dt(cfg)
    p3: dict = {"shim": "Config.dt_from_courant -> stable_dt(cfg)"}
    try:
        times, amps = cw.run_capillary_wave(cfg, 0.2, 0.005, cfg.steps, cfg.output_every)
        p3["harness_completed"] = True
        p3["n_samples"] = len(amps)
        p3["amplitude_min"] = float(min(amps))
        p3["amplitude_max"] = float(max(amps))
        p3["amplitude_signed_values"] = any(a < 0 for a in amps)
        period = cw.find_period(times, amps)
        p3["period_measured_s"] = period
        p3["period_is_none"] = period is None
        p3["frequency_error"] = None
        if period is not None:
            omega_ref = math.sqrt(0.072 * (2 * math.pi / 0.2) ** 3 / cfg.rho0)
            t_ref = 2 * math.pi / omega_ref
            p3["frequency_error"] = abs(period - t_ref) / t_ref
        # ---- P4: same estimator on a signed series of the same period -------
        omega_ref = math.sqrt(0.072 * (2 * math.pi / 0.2) ** 3 / cfg.rho0)
        t_ref = 2 * math.pi / omega_ref
        signed = [0.005 * math.cos(omega_ref * t) for t in times]
        p4_signed = cw.find_period(times, signed)
        p4_abs = cw.find_period(times, [abs(s) for s in signed])
        res["P4_period_estimator"] = {
            "reference_period_s": t_ref,
            "period_on_signed_series_s": p4_signed,
            "period_on_abs_series_s": p4_abs,
            "period_on_harness_series_s": period,
        }
        res["amplitude_series"] = {
            "times_s": [float(t) for t in times],
            "amplitudes_m": [float(a) for a in amps],
        }
    except Exception as exc:  # harness aborts -> record it verbatim
        p3["harness_completed"] = False
        p3["exception_type"] = type(exc).__name__
        p3["exception_message"] = str(exc)
        res["P4_period_estimator"] = {"note": "harness aborted before P4"}
    res["P3_shimmed_harness"] = p3

    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
