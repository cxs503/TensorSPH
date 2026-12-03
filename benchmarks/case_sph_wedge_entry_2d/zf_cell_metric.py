"""The case-pool acceptance cell of CASE-SPH-WEDGE-ENTRY-2D, computed from committed artefacts.

Why this script exists
----------------------
The feature ledger (``feature_ledger.slug = 'CASE-SPH-WEDGE-ENTRY-2D'``) states the
acceptance criterion of the case:

    metric   : peak slamming pressure coefficient on the wetted wedge surface
    reference: Zhao & Faltinsen (1993), J. Fluid Mech. 246:593
               (DOI 10.1017/S002211209300028X), beta = 30 deg, constant velocity
    tolerance: < 15 %

Two different denominators are involved and conflating them is the defect class this
script is built to prevent:

* the **primary** Zhao & Faltinsen (1993) table value at beta = 30 deg is
  **WITHHELD** in ``refs.json`` (closed access, no registered copy in the
  ecosystem).  It stays empty -- reporting a remembered number there would be
  fabrication;
* a **tracked secondary** value exists: Jain, Novakovic, Bogaert & van der Meer
  (2022), J. Fluid Mech. 934, A26, Table 1, column ``COM`` (the composite
  solution of Zhao & Faltinsen 1993), open access and peer reviewed.  Its number
  is stated in ``rho V^2`` units; this case works in ``q = 0.5 rho V^2`` units,
  so the denominator is twice the table value.  It is cross-checked against the
  *exact* self-similar solution (the ``EIM`` column of the same table), which is
  an independent number obtained by a different method.

No reference number is typeset in this file: ``refs.json`` is the single source of
truth and every value below is read from it.

The in-repo acceptance test (``tests/test_case_sph_wedge_entry_2d_acceptance.py``)
grades the case against the *same-operator* Wagner anchor, because that is the
self-consistency question the SPH solver can answer without any external number.
This script answers the *other* question -- the one the case pool asks -- and it
does so without inventing a primary-source value:

    ref_q        = 2 * value_rho_v2            (the factor-2 normalisation trap)
    obs_g        = by_frames["61"].resolution_band.peak_median   (ensemble peak)
    U_g          = max(resolution_band.spread_rel, jackknife_rel)
    judgeable_g  <=> U_g <= 0.15                (recomputed, never read from file)
    err_g        = (obs_g - ref_q) / ref_q      (signed, relative)

The verdict is read off the **judgeable** grids only; a grid whose estimator
spread exceeds the tolerance carries no information about the physics (that is
the trap documented in m18382) and is reported as such, never as a PASS.

Usage
-----
::

    PYTHONPATH=src python3 benchmarks/case_sph_wedge_entry_2d/zf_cell_metric.py \
        --ens-dir docs/artifacts/case_sph_wedge_entry_2d_ensemble \
        --out docs/artifacts/case_sph_wedge_entry_2d_zf_cell/zf_cell_metric.json

Nothing here changes the solver, the case definition, a threshold or a reference
value; it only reads committed artefacts and re-derives the comparison.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "case_sph_wedge_entry_2d"
REFS_JSON = BENCH / "refs.json"
DEFAULT_ENS = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ensemble"
DEFAULT_OUT = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_zf_cell"

TOLERANCE = 0.15          # the case-pool tolerance (< 15 %), from feature_ledger
FRAME_COUNT = "61"        # the pre-declared ensemble size
GRID_TAGS = ("dx4mm", "dx2mm", "dx1mm", "dx0.5mm")


# --------------------------------------------------------------------------- #
# reference cell
# --------------------------------------------------------------------------- #
def load_refs(path: Path = REFS_JSON) -> dict:
    return json.loads(Path(path).read_text())


def reference_cell(refs: dict) -> dict:
    """The Zhao & Faltinsen beta = 30 deg cell, exactly as ``refs.json`` states it.

    Returns the primary cell (expected WITHHELD), the tracked secondary value
    used as the acceptance denominator and its independent cross-check.
    """
    zf = next(r for r in refs["references"] if r["id"] == "zhao_faltinsen_1993")
    jain = next(r for r in refs["references"]
                if r["id"] == "jain_novakovic_bogaert_vandermeer_2022_table1")

    primary_value = zf.get("table_or_figure_value_beta_30")
    sec = zf.get("beta30_via_open_source") or {}
    value_rho_v2 = float(sec["value_rho_v2"])
    value_q = float(sec["value_q_units"])

    # normalisation guard: the table is in rho V^2 units, the case uses q = rho V^2 / 2
    norm_err = abs(value_q - 2.0 * value_rho_v2) / value_q

    # independent cross-check: the exact self-similar solution (EIM column)
    eim_rho_v2 = float(jain["cp_max_rho_v2"]["30"]["EIM"])
    eim_q = 2.0 * eim_rho_v2
    cross_err = abs(value_q - eim_q) / value_q

    return {
        "primary": {
            "id": zf["id"],
            "citation": zf["citation"],
            "status": zf["status"],
            "table_or_figure_value_beta_30": primary_value,
            "withheld_reason": zf.get("withheld_reason"),
        },
        "secondary": {
            "source_ref": sec.get("source_ref"),
            "column": sec.get("column"),
            "doi": sec.get("doi"),
            "value_rho_v2": value_rho_v2,
            "value_q_units": value_q,
            "provenance": "peer-reviewed open-access table reproducing the "
                          "Zhao & Faltinsen (1993) composite solution",
        },
        "cross_check": {
            "exact_similarity_rho_v2": eim_rho_v2,
            "exact_similarity_q": eim_q,
            "rel_diff": cross_err,
        },
        "normalisation_rel_err": norm_err,
        "ref_q": value_q,
    }


# --------------------------------------------------------------------------- #
# grid readings (recomputed from the committed ensemble artefacts)
# --------------------------------------------------------------------------- #
def grid_reading(artifact: dict, tag: str) -> dict:
    """Recompute the judge statistic and the judgeability of one grid."""
    frames = artifact["by_frames"]
    if FRAME_COUNT not in frames:
        raise KeyError(f"{tag}: frame count {FRAME_COUNT} not in artefact")
    f = frames[FRAME_COUNT]
    band = f["resolution_band"]
    obs = float(band["peak_median"])
    spread = float(band["spread_rel"])
    jackknife = float(f.get("jackknife_rel") or 0.0)
    uncertainty = max(spread, jackknife)
    return {
        "tag": tag,
        "dx": float(artifact["config"]["dx"]),
        "obs_peak": obs,
        "obs_peak_min": float(band["peak_min"]),
        "obs_peak_max": float(band["peak_max"]),
        "spread_rel": spread,
        "jackknife_rel": jackknife,
        "uncertainty": uncertainty,
        "judgeable": uncertainty <= TOLERANCE,
        "pooled_samples": f.get("pooled_samples"),
        "mean_wet_nodes": f.get("mean_wet_nodes"),
        "steps": artifact.get("steps"),
        "wall_seconds": artifact.get("wall_seconds"),
        "threads": (artifact.get("environment") or {}).get("threads"),
        "wagner_cp_max": artifact.get("wagner_cp_max"),
    }


def read_grids(ens_dir: Path) -> dict:
    """Read every ensemble artefact of a directory, keyed by its grid tag."""
    out = {}
    for path in sorted(Path(ens_dir).glob("ensemble_*.json")):
        art = json.loads(path.read_text())
        dx_mm = float(art["config"]["dx"]) * 1e3
        tag = f"dx{dx_mm:g}mm"
        out[tag] = grid_reading(art, tag)
        out[tag]["artifact"] = str(path)
    return out


# --------------------------------------------------------------------------- #
# the metric
# --------------------------------------------------------------------------- #
def evaluate(refs: dict, grids: dict) -> dict:
    cell = reference_cell(refs)
    ref_q = cell["ref_q"]
    rows = []
    for tag in GRID_TAGS:
        g = grids.get(tag)
        if g is None:
            rows.append({"tag": tag, "present": False})
            continue
        err = (g["obs_peak"] - ref_q) / ref_q
        row = dict(g)
        row.update({
            "present": True,
            "ref_q": ref_q,
            "err_rel": err,
            "err_pct": 100.0 * err,
            "within_tolerance": abs(err) < TOLERANCE,
            "carries_information": g["judgeable"],
        })
        rows.append(row)

    judged = [r for r in rows if r.get("present") and r["judgeable"]]
    if not judged:
        verdict = {"verdict": "NOT_DECIDABLE",
                   "reason": "no grid has an estimator spread below the 15 % tolerance"}
    else:
        passing = [r for r in judged if r["within_tolerance"]]
        verdict = {
            "verdict": "PASS" if passing else "FAIL",
            "judgeable_grids": [r["tag"] for r in judged],
            "grids_within_tolerance": [r["tag"] for r in passing],
            "reason": ("peak Cp on the judgeable grid(s) is inside the 15 % "
                       "tolerance of the tracked Zhao & Faltinsen (1993) "
                       "composite value" if passing else
                       "judgeable grid(s) exceed the 15 % tolerance"),
        }
    return {
        "case": "CASE-SPH-WEDGE-ENTRY-2D",
        "script": "benchmarks/case_sph_wedge_entry_2d/zf_cell_metric.py",
        "metric": "peak slamming pressure coefficient Cp = p / (0.5 rho V^2)",
        "tolerance_rel": TOLERANCE,
        "frame_count": FRAME_COUNT,
        "reference_cell": cell,
        "grids": rows,
        "verdict": verdict,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ens-dir", type=Path, default=DEFAULT_ENS)
    ap.add_argument("--refs", type=Path, default=REFS_JSON)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    refs = load_refs(args.refs)
    grids = read_grids(args.ens_dir)
    report = evaluate(refs, grids)
    report["ensemble_dir"] = str(args.ens_dir)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "zf_cell_metric.json"
    path.write_text(json.dumps(report, indent=1, sort_keys=True))

    cell = report["reference_cell"]
    print(f"[zf-cell] primary Z&F 1993 cell: status={cell['primary']['status']} "
          f"value={cell['primary']['table_or_figure_value_beta_30']}")
    print(f"[zf-cell] denominator (tracked secondary {cell['secondary']['source_ref']}, "
          f"column {cell['secondary']['column']}): ref_q={cell['ref_q']:.4f} "
          f"(cross-check exact similarity {cell['cross_check']['exact_similarity_q']:.4f}, "
          f"diff {cell['cross_check']['rel_diff']*100:.2f} %)")
    print(f"{'grid':>8} {'obs_peak':>9} {'U':>7} {'judgeable':>10} "
          f"{'err vs ref':>11} {'tol<15%':>8}")
    for r in report["grids"]:
        if not r.get("present"):
            print(f"{r['tag']:>8}  (absent)")
            continue
        print(f"{r['tag']:>8} {r['obs_peak']:9.4f} {r['uncertainty']*100:6.1f}% "
              f"{str(r['judgeable']):>10} {r['err_pct']:+10.2f}% "
              f"{str(r['within_tolerance']):>8}")
    print(f"[zf-cell] verdict: {report['verdict']['verdict']} -- "
          f"{report['verdict']['reason']}")
    print(f"[zf-cell] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
