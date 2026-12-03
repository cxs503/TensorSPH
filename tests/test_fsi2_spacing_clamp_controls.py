"""Check the root discretization on both sides of a spacing comparison."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/xval_fsi2"))
from compare_reflected_spacing import compare


@pytest.mark.parametrize("change_coarse", [True, False])
@pytest.mark.parametrize(("field", "value"), [("half_cell_clamp", False), ("trapezoidal_beam_traction", True),
                                               ("fluid_side_beam_pressure", True), ("affine_beam_pressure", True),
                                               ("beam_pressure_amplification_limit", 2.)])
def test_half_clamp_spacing_requires_the_declared_control(tmp_path, change_coarse, field, value):
    source = ROOT / "docs/xval_fsi2/assets"
    coarse = "reflected-half-clamp-dx002-25s.json"
    fine = "reflected-half-clamp-dx001-controls.json"
    meta = json.loads((source/coarse).read_bytes())
    controls = json.loads((source/fine).read_bytes())
    if change_coarse:
        meta["case"][field] = value
    else:
        controls[field] = value
    (tmp_path/coarse).write_text(json.dumps(meta))
    (tmp_path/fine).write_text(json.dumps(controls))
    with pytest.raises(ValueError, match="matching clamps"):
        compare(tmp_path, 25, half_cell_clamp=True)
