#!/usr/bin/env python3
"""Cluster wrapper v2: robust output (stdout + top-level file), smaller chunk."""
import sys, os, json, time, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "SPH-VORTEX-RING-3D"))
import torch
torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
import run as R

# Reduce the pair-search chunk to bound peak memory (heap-corruption guard).
R.periodic_pairs_3d.__defaults__ = (256,)

t0 = time.time()
try:
    rc = R.main(["--L-over-dx", "20", "--t-end", "0.5",
                 "--out", "benchmarks/SPH-VORTEX-RING-3D/out",
                 "--mission-id", "m33189", "--round", "2"])
except Exception:
    traceback.print_exc()
    rc = 1

# Write a top-level copy + print the full verdict to stdout.
try:
    v = json.loads(open("benchmarks/SPH-VORTEX-RING-3D/out/verdict.json").read())
    r = json.loads(open("benchmarks/SPH-VORTEX-RING-3D/out/results.json").read())
    with open("/tmp/vr_verdict.json", "w") as f:
        json.dump(v, f, indent=1, default=str)
    with open("/tmp/vr_results.json", "w") as f:
        json.dump(r, f, indent=1, default=str)
    print("\n=== COMPACT SUMMARY ===")
    print(json.dumps({k: v.get(k) for k in
                      ("verdict", "primary_arm", "rel_error", "notes", "got")},
                     indent=1, default=str))
    # also dump the z_centre history for the report
    for run in r.get("runs", []):
        hist = run.get("history", [])
        print(f"=== HISTORY (dx={run.get('dx')}) ===")
        for hrow in hist[::max(1, len(hist)//40)]:
            print(json.dumps(hrow, default=str))
    print(f"wall={time.time()-t0:.0f}s rc={rc}")
except Exception as e:
    print(f"SUMMARY FAILED: {e}  wall={time.time()-t0:.0f}s rc={rc}")
sys.exit(rc)
