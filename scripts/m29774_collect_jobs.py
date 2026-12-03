#!/usr/bin/env python3
"""Collect the raw stdout of this round's cluster jobs into the repository.

The platform's L4 benchmark criterion (``POST /tensor/bench/results``) re-computes
ref/got from the *raw stdout of a cluster job*, so that stdout is evidence and
belongs in the tree.  This script copies it out of the queue's job log, hashes it
and records the job metadata (command, node, rc) in
``docs/m29774/cluster_jobs.json``.

Usage
-----
::

    PYTHONPATH=src python3 scripts/m29774_collect_jobs.py 7130 7131 7136 ...
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROUND = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774"
JOBS_JSON = ROOT / "docs" / "m29774" / "cluster_jobs.json"
JOB_LOG_DIR = pathlib.Path("/root/tp-agent/cluster/jobs")


def job_row(jid: int) -> dict | None:
    q = subprocess.run(
        ["psql", "-h", "127.0.0.1", "-U", "postgres", "-d", "tensorplatform", "-tAc",
         f"select json_build_object('jid', id, 'state', state, 'rc', rc, 'node', node, "
         f"'mid', mid, 'cmd', cmd, 'cores', cores, 'timeout', timeout) "
         f"from cluster_jobs where id={jid}"],
        capture_output=True, text=True)
    if q.returncode != 0 or not q.stdout.strip():
        return None
    return json.loads(q.stdout.strip())


def stdout_of(jid: int) -> str | None:
    rec = log_record(jid)
    return rec.get("output_tail") if rec else None


def log_record(jid: int) -> dict | None:
    """The raw queue log record of a job (the authoritative rc and stdout)."""
    path = JOB_LOG_DIR / f"cj{jid}.log"
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and "output_tail" in rec:
            return rec
    return None


def main(argv=None) -> int:
    argv = list(argv) if argv is not None else sys.argv[1:]
    jids = [int(a) for a in argv] or sorted(
        int(p.stem[2:]) for p in JOB_LOG_DIR.glob("cj71*.log"))
    ROUND.mkdir(parents=True, exist_ok=True)
    out = []
    for jid in jids:
        row = job_row(jid)
        if row is None:
            print(f"[jobs] cj{jid}: no cluster_jobs row")
            continue
        text = stdout_of(jid)
        rel = None
        if text is not None:
            path = ROUND / f"job_cj{jid}.stdout.txt"
            path.write_text(text)
            rel = str(path.relative_to(ROOT))
            row["stdout_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        row["stdout_file"] = rel
        # the raw log is the authoritative record of the exit code: the queue's
        # own bookkeeping wrote rc=0 for jobs that died with rc=134
        rec = log_record(jid)
        if rec is not None:
            row["rc_db"] = row.get("rc")
            row["rc"] = rec.get("rc")
            row["rc_source"] = "cluster job log" 
        out.append(row)
        print(f"[jobs] cj{jid}: {row['state']} rc={row['rc']} node={row['node']} "
              f"stdout={rel}")
    known = {}
    if JOBS_JSON.exists():
        for row in json.loads(JOBS_JSON.read_text()):
            known[row["jid"]] = row
    for row in out:
        known[row["jid"]] = row
    merged = [known[j] for j in sorted(known)]
    JOBS_JSON.parent.mkdir(parents=True, exist_ok=True)
    JOBS_JSON.write_text(json.dumps(merged, indent=1, sort_keys=True))
    print(f"[jobs] wrote {JOBS_JSON.relative_to(ROOT)} ({len(merged)} jobs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
