"""Regression test for SPH-SPHERE-ADDED-MASS-3D (R3 sign fix).

Verifies that the added-mass coefficient is positive after the sign fix.
At n=16, Ca should be > 0.5 (under-resolved SPH over-predicts added mass).
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # tests/ -> m35178/
BENCH_DIR = REPO / "benchmarks" / "SPH-SPHERE-ADDED-MASS-3D"


class TestSphereAddedMassSignFix(unittest.TestCase):
    def run_benchmark(self, n: int) -> dict:
        """Run the benchmark script and return the result dict."""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO / "src")
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        result = subprocess.run(
            [sys.executable, str(BENCH_DIR / "run.py"), "--n", str(n), "--out", str(BENCH_DIR)],
            env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, f"Benchmark failed: {result.stderr}")
        # Read the saved JSON
        case_file = BENCH_DIR / "cases" / f"sphere_added_mass_3d_n{n}.json"
        with open(case_file) as f:
            return json.load(f)

    def test_ca_positive_at_n16(self):
        """At n=16, Ca should be positive (sign fix verified) and > 0.5 (resolution limit)."""
        res = self.run_benchmark(16)
        self.assertGreater(res["Ca_measured"], 0.0, "Ca should be positive after sign fix")
        self.assertGreater(res["Ca_measured"], 0.5, "Under-resolved SPH over-predicts Ca")
        self.assertAlmostEqual(res["Ca_measured"], 0.89, delta=0.05)


if __name__ == "__main__":
    unittest.main()
