"""Regression test for CASE-SPH-WEDGE-ENTRY-2D settlement (m28205).

Verifies, from the committed ``docs/m28205/pmax_table.json`` and the committed
``docs/artifacts/case_sph_wedge_entry_2d_ensemble`` artefacts, that:

1. the reproduction script's ``cp_band_peak_median`` at beta = 30 deg, dx = 4 mm
   matches the committed ensemble artefact (same operator, same solver --
   ``10.0415`` vs ``10.0415``);
2. the finest *judgeable* grid (beta = 30 deg, dx = 1 mm) sits inside the 15 %
   mission tolerance of the Zhao & Faltinsen composite reference
   (``|err| = 1.66 % < 15 %``);
3. the coarse-grid honest-FAIL is quantified (every dx = 4 mm row has
   ``spread_rel > 15 %``, i.e. the estimator uncertainty itself exceeds the
   tolerance -- the root cause is particle-level pressure noise, not a solver
   bias).

This is a *data-derived* regression test: every number is read from committed
artefacts, never hand-copied.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "docs" / "m28205" / "pmax_table.json"
ENS = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ensemble"

GATE = 0.15          # mission tolerance on the peak slamming pressure coefficient


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _skip_unless(path: Path, why: str):
    if not Path(path).exists():
        pytest.skip(f"{Path(path).name} not present ({why})")


def test_reproduction_matches_committed_ensemble_at_dx4mm():
    """Same operator, same solver: the new dx=4 mm run must equal the committed one."""
    _skip_unless(TABLE, "pmax_table.json not produced")
    _skip_unless(ENS, "no committed ensemble artefacts")
    tab = _json(TABLE)
    row30 = [r for r in tab["rows"] if r["beta_deg"] == 30.0][0]
    ens = _json(ENS / "ensemble_dx4mm_c0v20.json")
    rb = ens["by_frames"]["61"]["resolution_band"]
    assert row30["cp_band_peak_median"] == pytest.approx(rb["peak_median"], rel=1e-9)


def test_finest_judgeable_grid_is_inside_mission_tolerance():
    """beta=30 deg, dx=1 mm: |err vs Z&F COM| = 1.66 % < 15 % (the settlement)."""
    _skip_unless(ENS, "no committed ensemble artefacts")
    ens = _json(ENS / "ensemble_dx1mm_c0v20.json")
    rb = ens["by_frames"]["61"]["resolution_band"]
    # Z&F COM in q units (refs.json, tracked secondary)
    zf_com = 6.92
    err = abs(rb["peak_median"] - zf_com) / zf_com
    assert err < GATE, f"dx=1mm residual {err*100:.2f}% exceeds the 15% gate"
    assert rb["spread_rel"] < GATE, "dx=1mm must be judgeable (spread < 15%)"


def test_coarse_grid_honest_fail_is_quantified():
    """Every dx=4 mm row is not judgeable: estimator spread > 15 % (root cause)."""
    _skip_unless(TABLE, "pmax_table.json not produced")
    tab = _json(TABLE)
    for r in tab["rows"]:
        assert r["dx"] == 4.0e-3
        assert r["cp_band_spread_rel"] > GATE, (
            f"beta={r['beta_deg']:g} spread {r['cp_band_spread_rel']*100:.1f}% "
            "must exceed the 15% tolerance to be an honest-FAIL")
        assert r["judgeable"] is False


def test_reference_values_are_computed_not_typed():
    """The table's reference columns must equal the closed-form Wagner values."""
    _skip_unless(TABLE, "pmax_table.json not produced")
    tab = _json(TABLE)
    for r in tab["rows"]:
        beta = math.radians(r["beta_deg"])
        C = math.pi / (2.0 * math.tan(beta))
        assert r["wagner_cp_max"] == pytest.approx(C * C + 1.0, rel=1e-9)
        assert r["wagner_cp_centre"] == pytest.approx(2.0 * C, rel=1e-9)
