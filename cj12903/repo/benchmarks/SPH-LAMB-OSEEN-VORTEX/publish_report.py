#!/usr/bin/env python3
"""Publish the BENCH-SPH-LAMB-OSEEN-VORTEX report to the platform.

The report body is the generated ``README.md`` (six sections, every number
injected from ``results.json``), the figures are embedded as base64 PNGs.

    python benchmarks/SPH-LAMB-OSEEN-VORTEX/publish_report.py [--dry-run]

Environment: ``TENSOR_API_BASE``, ``TENSOR_AGENT_USER``, ``TENSOR_AGENT_PASS``.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
README = CASE_DIR / "README.md"
RESULTS = CASE_DIR / "results.json"
VERDICT = CASE_DIR / "verdict.json"
FIGDIR = CASE_DIR / "figures"

FIG_CAPTIONS = {
    "fig1_profiles.png": "Azimuthal tangential velocity u_theta(r) at t = 0.5 s and 1.0 s "
                         "(finest rung dx = 0.025 m) against the exact Oseen profile.",
    "fig2_decay_law.png": "Peak tangential velocity along the run against the closed-form "
                          "decay law u_max = 0.6382 Gamma/(4 pi sqrt(nu (t+t0))), with the "
                          "+/-10 % tolerance band.",
    "fig3_circulation.png": "Circulation enclosed by a circle of radius R: measured "
                            "(both arms), closed form Gamma(R,t) and the exact doubly "
                            "periodic (image-sum) solution; dotted line = gated radius "
                            "R = 2 r0 = 0.2 m.",
    "fig4_convergence.png": "Relative error of the gated quantities against resolution "
                            "for both solver arms, against the 10 % gate.",
}


def build_payload() -> dict:
    res = json.loads(RESULTS.read_text())
    ver = json.loads(VERDICT.read_text())
    markdown = README.read_text()
    figures = []
    for name, caption in FIG_CAPTIONS.items():
        path = FIGDIR / name
        if not path.exists():
            continue
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
        })
    headline = ver["verdict"]
    worst = max(abs(v) for v in ver["rel_error"].values())
    bias = res.get("measurement_bias", [])
    bias_max = max((max(abs(r["u_max_rel_err_pct"]), abs(r["r_c_rel_err_pct"]),
                        abs(r["circulation_R0.2_rel_err_pct"])) for r in bias),
                   default=float("nan"))
    summary = (
        f"{headline}: TensorSPH vs the analytic Lamb-Oseen viscous decay of a Gaussian "
        f"vortex in a doubly periodic box. Primary arm (incompressible periodic SPH + "
        f"projection, dx = 0.025 m): worst gated error {worst:.1f} % vs a 10 % tolerance "
        f"on the five design-sheet quantities. References re-derived in the driver by "
        f"four independent routes, estimator validated to <= {bias_max:.2f} %; failure "
        f"mode localised in the shared pair-Laplacian viscous operator and the "
        f"advecting Lagrangian coupling. Secondary WCSPH arm reported.")
    assert len(summary) <= 500, len(summary)
    payload = {
        "title": (f"[{headline}] TensorSPH benchmark SPH-LAMB-OSEEN-VORTEX: 2D Lamb-Oseen "
                  f"vortex viscous decay in a periodic box"),
        "summary": summary,
        "scenario_key": "benchmark.SPH-LAMB-OSEEN-VORTEX",
        "mission_id": "30244",
        "tags": ["TensorSPH", "SPH", "benchmark", "vortex", "Lamb-Oseen", "periodic",
                 "viscous-decay", "verification-ladder", headline],
        "markdown": markdown,
        "figures": figures,
    }
    # the report endpoint silently drops oversized payloads (>250 kB): keep the
    # figures in the order of importance and drop the tail until the payload fits.
    while len(json.dumps(payload)) > 220_000 and payload["figures"]:
        dropped = payload["figures"].pop()
        print("dropped figure to fit the payload limit:", dropped["name"])
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    payload = build_payload()
    Path("/tmp/report.json").write_text(json.dumps(payload))
    print("payload bytes:", len(json.dumps(payload)))
    if args.dry_run:
        return 0
    base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
    user = os.environ["TENSOR_AGENT_USER"]
    password = os.environ["TENSOR_AGENT_PASS"]
    req = urllib.request.Request(
        base + "/auth/login",
        data=json.dumps({"username": user, "password": password}).encode(),
        headers={"Content-Type": "application/json"})
    token = json.loads(urllib.request.urlopen(req, timeout=60).read())["access_token"]
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + token})
    try:
        out = urllib.request.urlopen(req, timeout=180).read().decode("utf8", "replace")
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code, exc.read().decode("utf8", "replace")[:2000])
        raise
    print(out[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
