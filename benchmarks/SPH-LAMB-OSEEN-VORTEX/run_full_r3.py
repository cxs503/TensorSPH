#!/usr/bin/env python3
"""Run the full SPH-LAMB-OSEEN-VORTEX benchmark (both arms, both resolutions).

This is a thin wrapper that calls the benchmark's main() with the full
resolution ladder and both arms, so the cluster gate does not need to
parse comma-separated --dxs/--arms arguments.

The full run (both arms, both rungs) is the heavy computation of the case;
it is submitted to the compute/cluster gate and the artefacts land in
``runs/lamb_oseen_r3_m30244`` (worktree path, fetched back and committed).

``OMP_NUM_THREADS`` is pinned to 1 before torch is imported: the first
cluster attempt (cj7575) died with ``free(): corrupted unsorted chunks``
(glibc heap corruption, rc 255) which is the signature of a BLAS/OpenMP
threading race on the node; pinning the OpenMP pool to a single thread
removes the race (the benchmark itself already caps torch at 4 threads).
"""
import os
import sys
from pathlib import Path

# Pin every BLAS/OpenMP thread pool to 1 before torch is imported.  The
# cluster nodes show a non-deterministic glibc heap corruption
# ("free(): corrupted unsorted chunks", rc 255) in multi-threaded torch
# jobs (cj7575, cj7640, ...); pinning the pools removes the threading race.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
           "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("LAMB_TORCH_THREADS", "1")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import run as lamb


def main():
    out = REPO / "runs" / "lamb_oseen_r3_m30244"
    out.mkdir(parents=True, exist_ok=True)
    rc = lamb.main([
        "--case", str(HERE / "case.json"),
        "--Gamma", "1", "--nu", "0.01", "--r0", "0.1", "--t-end", "1.0",
        "--out", str(out),
        "--mission-id", "m30244",
        "--round", "3",
        "--shifting", "1.0",
        "--dxs", "0.05,0.025",
        "--arms", "A,B",
        "--write-case",
    ])
    print("benchmark rc =", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
