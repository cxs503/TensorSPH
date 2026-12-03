"""Machine check of the case-pool acceptance cell of CASE-SPH-WEDGE-ENTRY-2D.

Why this file exists (m29774)
-----------------------------
The feature ledger states the case-pool criterion for
``CASE-SPH-WEDGE-ENTRY-2D``:

    metric    : peak slamming pressure coefficient Cp = p / (0.5 rho V^2)
    reference : Zhao & Faltinsen (1993), J. Fluid Mech. 246:593 (beta = 30 deg,
                constant velocity), tolerance < 15 %

The in-repo acceptance test (``tests/test_case_sph_wedge_entry_2d_acceptance.py``)
grades the case against the *same-operator Wagner anchor* -- the self-consistency
question the solver can answer without any external number -- and leaves the
Zhao & Faltinsen cell empty because the primary article is closed access.

That leaves the case-pool criterion itself ungraded inside the repository: the
number the platform compares against (``tensor_benchmark_cases.id = 247``,
ref = 6.92) was registered by hand from a tracked secondary source, with no
test able to fail if the artefacts, the normalisation or the reference drift.
This file closes that gap *without* inventing a primary-source value:

* the primary cell must stay empty and WITHHELD (fabrication guard),
* the denominator must be the tracked secondary value, its ``rho V^2`` -> ``q``
  normalisation must be the factor 2, and it must agree with the independent
  exact self-similar solution (EIM column) to within 1 %,
* the judge statistic and the judgeability of every grid are **recomputed**
  from the committed ensemble artefacts (never read from a stored verdict),
* every judgeable grid must sit inside the 15 % tolerance, and
* the reading must agree with the independent ladder implementation
  (``benchmarks/case_sph_wedge_entry_2d/ladder_closure.py``), so the two
  graders cannot drift apart silently.

Non-judgeable grids are reported, never dropped and never counted as a PASS:
a grid whose estimator spread exceeds the tolerance carries no information
about the physics (m18382).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "case_sph_wedge_entry_2d"
REFS_JSON = BENCH / "refs.json"
ENS_DIR = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ensemble"
LADDER_JSON = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ladder" / "ladder_closure.json"

sys.path.insert(0, str(BENCH))
zf_cell_metric = pytest.importorskip(
    "zf_cell_metric", reason="zf_cell_metric.py not importable from the benchmark dir")


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _tracked(rel: str) -> bool:
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", rel],
                       capture_output=True, text=True)
    return r.returncode == 0


# --------------------------------------------------------------------------- #
# 1. the reference cell: primary stays empty, secondary is used with provenance
# --------------------------------------------------------------------------- #
class TestReferenceCell:
    def test_primary_zhao_faltinsen_cell_stays_empty(self):
        refs = _json(REFS_JSON)
        zf = next(r for r in refs["references"] if r["id"] == "zhao_faltinsen_1993")
        assert zf["status"] == "WITHHELD"
        assert zf["table_or_figure_value_beta_30"] is None, \
            "a primary-source value was typeset without a registered copy of the paper"
        assert zf["withheld_reason"] and zf["what_would_close_it"]

    def test_denominator_is_the_tracked_secondary_value(self):
        cell = zf_cell_metric.reference_cell(_json(REFS_JSON))
        sec = cell["secondary"]
        assert sec["source_ref"] == "jain_novakovic_bogaert_vandermeer_2022_table1"
        assert sec["column"] == "COM"
        assert sec["doi"] == "10.1017/jfm.2021.1129"
        assert cell["primary"]["status"] == "WITHHELD"

    def test_q_normalisation_is_the_factor_two(self):
        """The Jain table is in rho V^2 units; the case uses q = 0.5 rho V^2."""
        cell = zf_cell_metric.reference_cell(_json(REFS_JSON))
        assert cell["normalisation_rel_err"] < 1e-12
        assert cell["ref_q"] == pytest.approx(2.0 * cell["secondary"]["value_rho_v2"],
                                              rel=1e-12)

    def test_denominator_agrees_with_the_exact_similarity_solution(self):
        """Independent cross-check: Dobrovolskaya's exact solution (EIM column)."""
        cell = zf_cell_metric.reference_cell(_json(REFS_JSON))
        assert cell["cross_check"]["rel_diff"] < 0.01

    def test_no_reference_number_is_typeset_in_the_metric_script(self):
        """refs.json stays the single source of truth for the denominator."""
        src = (BENCH / "zf_cell_metric.py").read_text()
        for literal in ("6.92", "3.46", "6.9"):
            assert literal not in src, f"{literal} is typeset in the metric script"


# --------------------------------------------------------------------------- #
# 2. the judge statistic and the judgeability are recomputed, not restated
# --------------------------------------------------------------------------- #
class TestJudgeStatistic:
    def test_grids_are_read_from_committed_artefacts(self):
        grids = zf_cell_metric.read_grids(ENS_DIR)
        assert grids, "no committed ensemble artefact"
        for tag, g in grids.items():
            rel = str(Path(g["artifact"]).relative_to(ROOT))
            assert _tracked(rel), f"{rel} is not committed, so CI cannot grade it"

    def test_judgeable_set_is_recomputed_and_non_empty(self):
        grids = zf_cell_metric.read_grids(ENS_DIR)
        judgeable = {t for t, g in grids.items() if g["judgeable"]}
        assert judgeable, "no grid has an estimator spread below the tolerance"

    def test_judgeability_matches_its_own_definition(self):
        grids = zf_cell_metric.read_grids(ENS_DIR)
        for tag, g in grids.items():
            assert g["uncertainty"] == pytest.approx(
                max(g["spread_rel"], g["jackknife_rel"]), rel=1e-12), tag
            assert g["judgeable"] == (g["uncertainty"] <= zf_cell_metric.TOLERANCE), tag

    def test_reading_agrees_with_the_independent_ladder_implementation(self):
        """Two independent graders of the same committed artefacts must agree."""
        ladder = _json(LADDER_JSON)
        grids = zf_cell_metric.read_grids(ENS_DIR)
        for row in ladder["grids"]:
            tag = row["tag"]
            if tag not in grids:
                continue
            assert grids[tag]["obs_peak"] == pytest.approx(row["obs_peak"], rel=1e-12), tag
            assert grids[tag]["judgeable"] == row["judgeable"], tag

    def test_non_judgeable_grids_are_reported_not_dropped(self):
        report = zf_cell_metric.evaluate(_json(REFS_JSON),
                                         zf_cell_metric.read_grids(ENS_DIR))
        tags = [r["tag"] for r in report["grids"] if r.get("present")]
        assert tags == list(zf_cell_metric.GRID_TAGS)
        for r in report["grids"]:
            if r.get("present"):
                assert "within_tolerance" in r and "carries_information" in r


# --------------------------------------------------------------------------- #
# 2b. this round's artefacts: the fresh (current-code) reading must agree with
#     the independent ladder implementation as well
# --------------------------------------------------------------------------- #
ROUND_ENS = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774" / "ensemble_all"
ROUND_LADDER = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774" / "ladder_closure.json"


class TestRoundArtifacts:
    def test_round_ladder_agrees_with_the_round_ensembles(self):
        ladder = _json(ROUND_LADDER)
        grids = zf_cell_metric.read_grids(ROUND_ENS)
        for row in ladder["grids"]:
            tag = row["tag"]
            if tag not in grids:
                continue
            assert grids[tag]["obs_peak"] == pytest.approx(row["obs_peak"], rel=1e-12), tag
            assert grids[tag]["judgeable"] == row["judgeable"], tag

    def test_round_artefacts_are_committed(self):
        for path in sorted(ROUND_ENS.glob("ensemble_*.json")):
            rel = str(path.relative_to(ROOT))
            assert _tracked(rel), f"{rel} is not committed"
        assert _tracked(str(ROUND_LADDER.relative_to(ROOT)))

    def test_round_metric_verdict_is_a_pass_on_the_judgeable_grid(self):
        report = zf_cell_metric.evaluate(_json(REFS_JSON),
                                         zf_cell_metric.read_grids(ROUND_ENS))
        judged = [r for r in report["grids"] if r.get("present") and r["judgeable"]]
        assert judged, "no judgeable grid in the round artefacts"
        assert report["verdict"]["verdict"] == "PASS"
        for r in judged:
            assert abs(r["err_rel"]) < zf_cell_metric.TOLERANCE


# --------------------------------------------------------------------------- #
# 3. the case-pool criterion itself
# --------------------------------------------------------------------------- #
class TestCasePoolCriterion:
    def test_every_judgeable_grid_is_inside_the_tolerance(self):
        report = zf_cell_metric.evaluate(_json(REFS_JSON),
                                         zf_cell_metric.read_grids(ENS_DIR))
        judged = [r for r in report["grids"] if r.get("present") and r["judgeable"]]
        assert judged, "no judgeable grid: the case cannot be graded"
        for r in judged:
            assert r["within_tolerance"], (
                f"{r['tag']}: peak Cp {r['obs_peak']:.4f} is {r['err_pct']:+.2f} % "
                f"from the reference {r['ref_q']:.4f}")
        assert report["verdict"]["verdict"] == "PASS"

    def test_the_verdict_never_counts_a_non_judgeable_grid(self):
        report = zf_cell_metric.evaluate(_json(REFS_JSON),
                                         zf_cell_metric.read_grids(ENS_DIR))
        listed = report["verdict"].get("grids_within_tolerance") or []
        for tag in listed:
            row = next(r for r in report["grids"] if r["tag"] == tag)
            assert row["judgeable"], f"{tag} is not judgeable but was counted"

    def test_metric_script_runs_and_writes_its_artefact(self, tmp_path):
        rc = zf_cell_metric.main(["--ens-dir", str(ENS_DIR),
                                   "--out", str(tmp_path)])
        assert rc == 0
        report = _json(tmp_path / "zf_cell_metric.json")
        assert report["case"] == "CASE-SPH-WEDGE-ENTRY-2D"
        assert report["tolerance_rel"] == 0.15
        assert report["reference_cell"]["primary"]["status"] == "WITHHELD"
        assert report["verdict"]["verdict"] in ("PASS", "FAIL", "NOT_DECIDABLE")
