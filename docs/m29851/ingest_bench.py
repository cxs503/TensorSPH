#!/usr/bin/env python3
"""Ingest the m29851 lake-at-rest cluster-job evidence into the platform.

The platform's L4 benchmark criterion (``tools/maturity_gate/benchmark_source.py``)
is satisfied only by a ``tensorbench_results`` row with ``source='cluster_job'``:
the ingest endpoint (``POST /tensor/bench/results``) re-computes ref/got/error
from the *raw stdout of the cluster job* bound to this mission.

This script hands the job ``cj7182`` (``benchmarks/lake_at_rest/run.py
--periodic-x`` + ``emit_metric.py``) to the platform and writes the L4 verdict
back to ``docs/m29851/l4_verdict_m29851.json``.

Usage::

    python3 docs/m29851/ingest_bench.py --revision <git-sha> --job 7182
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
API = "http://127.0.0.1:8010/api/v1"
ENV_FILE = pathlib.Path("/root/tp-agent/agent.env")
ROUND = ROOT / "docs" / "m29851"
BENCH_ID = "CASE-SPH-LAKE-AT-REST"
BENCH_VERSION = "1.0.0"
WORKLOAD_ID = "lake-at-rest-periodic-dx020-m29851"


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--revision", required=True, help="git sha of the code that ran")
    ap.add_argument("--job", type=int, default=7182, help="cluster job id (cjNNNN)")
    ap.add_argument("--mission", type=int, default=29851)
    args = ap.parse_args(argv)

    stdout_path = ROUND / f"job_cj{args.job}.stdout.txt"
    if not stdout_path.exists():
        raise SystemExit(f"[ingest] missing committed stdout {stdout_path}")
    stdout = stdout_path.read_text()

    spec = json.loads((ROUND / "benchmark_spec.json").read_text())
    spec["implementation"]["revision"] = args.revision
    result = {
        "schema_version": "1.0.0",
        "run_id": f"m{args.mission}-cj{args.job}",
        "benchmark": {"benchmark_id": BENCH_ID, "version": BENCH_VERSION},
        "implementation": {"project": "TensorSPH", "revision": args.revision},
        "workload": {"workload_id": WORKLOAD_ID, "version": BENCH_VERSION},
        "execution": {"status": "success"},
        "metrics": {},
        "validation": {},
    }
    body = {
        "mission_id": args.mission,
        "cluster_job_id": args.job,
        "spec": spec,
        "result": result,
        "workload_stdout": stdout,
    }
    token = login()
    out = _post(token, "/tensor/bench/results", body)
    print(f"[ingest] job cj{args.job} -> {json.dumps(out, ensure_ascii=False)[:500]}")

    verdict = _get(token, f"/tensor/bench/l4-verdict/{args.mission}")
    (ROUND / "l4_verdict_m29851.json").write_text(
        json.dumps(verdict, indent=1, sort_keys=True, ensure_ascii=False))
    print(f"[ingest] l4-verdict: {json.dumps(verdict, ensure_ascii=False)[:800]}")
    print(f"[ingest] wrote {ROUND / 'l4_verdict_m29851.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
