import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/xval_fsi2"))
import run_oss_matched as driver


def test_short_run_reports_archive_amplitudes_and_withholds_startup(tmp_path, monkeypatch):
    output = tmp_path / "run.json"
    monkeypatch.setattr(sys, "argv", ["oss_matched", "--dx", "0.05", "--warmup", "0",
                                       "--t-end", "0.01", "--out", str(output)])
    assert driver.main() == 0
    data = json.loads(output.read_text())
    for run, ref in data["reference"]["runs"].items():
        _, positions = driver.load_tip_series(run)
        for axis, key in enumerate(("tip_x_amplitude", "tip_y_amplitude")):
            assert ref[key] == pytest.approx(np.ptp(positions[:, axis]) / 20.)
    assert data["final_status"] == "WITHHELD"
    assert data["verdict"]["rows"] == []
    assert len(data["history"]["t"]) == 4
