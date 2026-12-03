#!/usr/bin/env python3
"""Hand this round's benchmark evidence to the platform for re-computation.

Why
---
The platform's L4 benchmark criterion is *not* satisfied by a number an agent
claims.  ``POST /tensor/bench/results`` re-computes ref/got/rel_error from the
raw stdout of a **cluster job bound to this mission**, and only a row with
``source='cluster_job'`` counts as proof
(``tools/maturity_gate/benchmark_source.py`` in TensorPlatform).

The previous round (m29681) registered two rows with ``source='local_fresh_run'``
and ``source='committed_artifact'``: in the platform's own L4 judge those are
``source_cluster_job=False``, so the delivery could not reach L4 no matter how
good the numbers were.  This script submits the rows the platform accepts, from
the job stdout committed in the repository.

Usage
-----
::

    PYTHONPATH=src python3 scripts/m29774_bench_ingest.py --revision <git sha> \
        --job 7135 --workload wedge-entry-2d-dx1mm-m29774 --dx 0.001
"""

from __future__ import annotations

import argparse
import json
import pathlib
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8010/api/v1"
ENV_FILE = pathlib.Path("/root/tp-agent/agent.env")
ROUND = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774"
BENCH_ID = "CASE-SPH-WEDGE-ENTRY-2D"
BENCH_VERSION = "1.0.0"
TOLERANCE = 0.15


def _env() -> dict:
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k] = v
    return env


def login() -> str:
    env = _env()
    user = env.get("TENSOR_AGENT_USER", "eco_admin")
    password = env.get("TENSOR_AGENT_PASS")
    req = urllib.request.Request(
        f"{API}/auth/login",
        data=json.dumps({"username": user, "password": password}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read().decode())
    token = body.get("access_token") or body.get("token")
    if not token:
        raise SystemExit(f"[ingest] login returned no token: {list(body)}")
    return token


def _post(token: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{API}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"[ingest] POST {path} -> {exc.code}: {exc.read().decode()[:800]}")


def _get(token: str, path: str) -> dict:
    req = urllib.request.Request(f"{API}{path}",
                                 headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def build_spec(workload_id: str, dx: float, revision: str) -> dict:
    return {
        "benchmark": {"benchmark_id": BENCH_ID, "version": BENCH_VERSION},
        "workload": {
            "workload_id": workload_id,
            "version": BENCH_VERSION,
            "command": [
                "python3", "benchmarks/case_sph_wedge_entry_2d/ensemble_peak.py",
                "--dx", repr(dx), "--frames", "61", "--threads", "8",
                "--out", "docs/artifacts/case_sph_wedge_entry_2d_m29774/ensemble_t8",
            ],
            "cwd": "TensorSPH",
            "precision": "float64",
            "env": {"OMP_NUM_THREADS": "8", "PYTHONPATH": "src"},
        },
        "implementation": {"project": "TensorSPH", "revision": revision},
        "execution": {"timeout_seconds": 3600},
        "evaluation": {
            "extract": {"format": "json_stdout"},
            "metrics": [{
                "name": "cp_peak",
                "got_pointer": "got.cp_peak",
                "ref_pointer": "ref.cp_peak",
                "tolerance_rel": TOLERANCE,
                "unit": "q",
                "better": "target",
            }],
        },
        "notes": ("peak slamming pressure coefficient of the wetted wedge face at "
                  "beta = 30 deg, constant entry velocity; the reference is the "
                  "tracked secondary value of the Zhao & Faltinsen (1993) "
                  "composite solution (the 1993 primary cell stays WITHHELD in "
                  "benchmarks/case_sph_wedge_entry_2d/refs.json)"),
    }


def build_result(workload_id: str, revision: str, run_id: str) -> dict:
    return {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "benchmark": {"benchmark_id": BENCH_ID, "version": BENCH_VERSION},
        "implementation": {"project": "TensorSPH", "revision": revision},
        "workload": {"workload_id": workload_id, "version": BENCH_VERSION},
        "execution": {"status": "success"},
        "metrics": {},
        "validation": {},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--revision", required=True, help="git sha of the code that ran")
    ap.add_argument("--job", type=int, required=True, help="cluster job id (cjNNNN)")
    ap.add_argument("--workload", required=True)
    ap.add_argument("--mission", type=int, default=29774)
    ap.add_argument("--dx", type=float, default=1.0e-3,
                    help="grid spacing of the job (for the spec's command)")
    args = ap.parse_args(argv)

    stdout_path = ROUND / f"job_cj{args.job}.stdout.txt"
    if not stdout_path.exists():
        raise SystemExit(f"[ingest] missing committed stdout {stdout_path}")
    stdout = stdout_path.read_text()

    token = login()
    spec = build_spec(args.workload, args.dx, args.revision)
    result = build_result(args.workload, args.revision, f"m{args.mission}-cj{args.job}")
    body = {
        "mission_id": args.mission,
        "cluster_job_id": args.job,
        "spec": spec,
        "result": result,
        "workload_stdout": stdout,
    }
    out = _post(token, "/tensor/bench/results", body)
    print(f"[ingest] job cj{args.job} -> {json.dumps(out, ensure_ascii=False)[:400]}")

    verdict = _get(token, f"/tensor/bench/l4-verdict/{args.mission}")
    path = ROOT / "docs" / "m29774" / "l4_verdict_m29774.json"
    path.write_text(json.dumps(verdict, indent=1, sort_keys=True, ensure_ascii=False))
    print(f"[ingest] l4-verdict: {json.dumps(verdict, ensure_ascii=False)[:600]}")
    print(f"[ingest] wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
