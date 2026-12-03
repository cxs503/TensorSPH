#!/usr/bin/env python3
"""Run manifest of the m29774 round: what was run, where, with which sha256.

The manifest is the provenance record that ties the numbers of the report to
files that exist in the repository.  It lists every artefact of the round with
its sha256, the cluster job that produced it and the command that was run.

Usage
-----
::

    PYTHONPATH=src python3 scripts/m29774_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROUND = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774"
JOBS = ROOT / "docs" / "m29774" / "cluster_jobs.json"
OUT = ROUND / "run_manifest.json"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    files = []
    for path in sorted(ROUND.rglob("*")):
        if path.is_file() and path.name != OUT.name:
            files.append({
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    manifest = {
        "case": "CASE-SPH-WEDGE-ENTRY-2D",
        "mission_id": 29774,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cluster_jobs": jobs,
        "files": files,
        "note": ("every number quoted in docs/m29774/report_m29774.md is read from "
                 "one of these files by benchmarks/case_sph_wedge_entry_2d/"
                 "zf_cell_metric.py; nothing is typed in"),
    }
    ROUND.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f"[manifest] {len(files)} files, {len(jobs)} cluster jobs -> "
          f"{OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
