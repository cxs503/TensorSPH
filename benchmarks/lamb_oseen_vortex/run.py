#!/usr/bin/env python3
"""Compatibility entry point for BENCH-SPH-LAMB-OSEEN-VORTEX.

The case lives in ``benchmarks/SPH-LAMB-OSEEN-VORTEX/`` (``case.json`` +
``run.py``); this module keeps the command line published with the design
sheet working unchanged:

    PYTHONPATH=src:. python benchmarks/lamb_oseen_vortex/run.py \
        --Gamma 1 --nu 0.01 --r0 0.1 --t-end 1.0 --out runs/lamb_oseen

It is a thin forwarder -- all physics, measurement and verdict logic live in
``benchmarks/SPH-LAMB-OSEEN-VORTEX/run.py``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

CASE_RUN = Path(__file__).resolve().parents[1] / "SPH-LAMB-OSEEN-VORTEX" / "run.py"

_spec = importlib.util.spec_from_file_location("lamb_oseen_case_run", CASE_RUN)
_case = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_case)


def main(argv=None) -> int:
    return _case.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
