"""Timing probe for the SPH-NACA0012-RE1000 case.

Measures the wall-clock cost of a few integration steps on the given device so
the full run can be planned (and compares cuda vs cpu when both are present).

    PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/probe_timing.py \
        --device auto --steps 20 --threads 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorsph.naca0012 import Naca0012Config, run_case  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-over-dx", type=int, default=20)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--devices", default="auto,cpu")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    out = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
           "threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        out["cuda_device"] = torch.cuda.get_device_name(0)
    for dev in [d.strip() for d in args.devices.split(",") if d.strip()]:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        dx = 1.0 / args.c_over_dx
        cfg = Naca0012Config(dx=dx, device=dev, settle_flowthrough=0.0,
                             measure_periods=0.05)
        try:
            t0 = time.time()
            run = run_case(cfg, max_steps=args.steps)
            dt_wall = time.time() - t0
            out[dev] = {
                "wall_s": dt_wall,
                "s_per_step": dt_wall / max(run.steps_taken, 1),
                "n_fluid": run.metrics["n_fluid"],
                "rho_min_over_rho0": run.metrics["rho_min_over_rho0"],
                "rho_max_over_rho0": run.metrics["rho_max_over_rho0"],
                "max_mach": run.metrics["max_mach"],
                "escaped": run.escaped,
            }
        except Exception as exc:  # pragma: no cover - diagnostic path
            out[dev] = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
