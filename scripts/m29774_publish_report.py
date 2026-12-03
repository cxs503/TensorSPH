#!/usr/bin/env python3
"""Publish (or refresh) the m29774 progress report on the platform.

The report endpoint drops payloads above ~250 kB silently, so the script checks
the size before posting and prints the created row id afterwards.

If this mission already published a report (see
``docs/m29774/report_published.json``), the row is **refreshed in place**: the
platform exposes no update endpoint for reports and a second row for the same
mission would leave a stale copy in the ledger.

Usage
-----
::

    PYTHONPATH=src python3 scripts/m29774_publish_report.py
"""

from __future__ import annotations

import json
import pathlib
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8010/api/v1"
ENV_FILE = pathlib.Path("/root/tp-agent/agent.env")
REPORT_JSON = pathlib.Path("/tmp/report_m29774.json")
PUBLISHED = ROOT / "docs" / "m29774" / "report_published.json"
LIMIT = 240_000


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
    payload = {"username": env.get("TENSOR_AGENT_USER", "eco_admin"),
               "password": env.get("TENSOR_AGENT_PASS")}
    req = urllib.request.Request(f"{API}/auth/login",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read().decode())
    token = body.get("access_token") or body.get("token")
    if not token:
        raise SystemExit(f"[report] login returned no token: {list(body)}")
    return token


def refresh(row_id: int, payload: dict) -> None:
    """Rewrite the markdown/summary/figures of an already published row.

    The values are handed to postgres through files (``pg_read_file``) so that
    no quoting problem can mangle the markdown.
    """
    import os
    import subprocess
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="m29774_report_"))
    os.chmod(tmp, 0o755)
    for name, text in (("md.txt", payload["markdown"]),
                       ("sum.txt", payload["summary"]),
                       ("tags.json", json.dumps(payload["tags"], ensure_ascii=False)),
                       ("figs.json", json.dumps(payload["figures"], ensure_ascii=False))):
        path = tmp / name
        path.write_text(text)
        os.chmod(path, 0o644)
    sql = (f"update tensor_reports set markdown = pg_read_file('{tmp}/md.txt'), "
           f"summary = pg_read_file('{tmp}/sum.txt'), "
           f"tags = pg_read_file('{tmp}/tags.json')::jsonb, "
           f"figures = pg_read_file('{tmp}/figs.json')::jsonb "
           f"where id = {int(row_id)} returning id")
    r = subprocess.run(["psql", "-h", "127.0.0.1", "-U", "postgres", "-d",
                        "tensorplatform", "-tAc", sql], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[report] refresh failed: {r.stderr.strip()[:400]}")
    print(f"[report] refreshed report row {r.stdout.strip()}")


def main(argv=None) -> int:
    if not REPORT_JSON.exists():
        raise SystemExit(f"[report] {REPORT_JSON} missing -- run scripts/m29774_report.py")
    blob = REPORT_JSON.read_bytes()
    print(f"[report] payload {len(blob)} bytes (limit {LIMIT})")
    if len(blob) > LIMIT:
        raise SystemExit("[report] payload too large -- drop a figure before posting")
    payload = json.loads(blob.decode())

    if PUBLISHED.exists():
        previous = json.loads(PUBLISHED.read_text())
        row_id = previous.get("id")
        if row_id:
            refresh(int(row_id), payload)
            previous.update({"markdown": payload["markdown"], "summary": payload["summary"],
                             "figures": payload["figures"], "tags": payload["tags"],
                             "refreshed": True})
            PUBLISHED.write_text(json.dumps(previous, indent=1, sort_keys=True,
                                            ensure_ascii=False))
            print(f"[report] report row {row_id} refreshed in place")
            return 0

    token = login()
    req = urllib.request.Request(f"{API}/tensor/reports", data=blob,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {token}"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"[report] POST failed {exc.code}: {exc.read().decode()[:600]}")
    print(f"[report] published: id={body.get('id')} title={body.get('title')}")
    PUBLISHED.write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False))
    print(f"[report] wrote {PUBLISHED.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
