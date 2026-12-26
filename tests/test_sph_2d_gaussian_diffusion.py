"""Regression test for SPH-2D-GAUSSIAN-DIFFUSION benchmark (m35299 round 3).

Verifies that the 2D Gaussian blob diffusion benchmark passes with the
corrected Gaussian-init peak reference and the well-posed L=8 domain.
"""
import json
import os
import subprocess
import sys

import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))


@pytest.mark.benchmark
def test_sph_2d_gaussian_diffusion_passes():
    """Run the benchmark with L=8 and res=64, verify PASS verdict."""
    bench_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmarks', 'SPH-2D-GAUSSIAN-DIFFUSION')
    out_file = os.path.join(bench_dir, 'verdict_test.json')
    
    cmd = [
        sys.executable,
        os.path.join(bench_dir, 'run.py'),
        '--T', '1.0',
        '--D', '1.0',
        '--res', '64',
        '--L', '8.0',
        '--out', out_file,
        '--device', 'cpu',
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=bench_dir)
    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"
    
    with open(out_file, 'r') as f:
        verdict_data = json.load(f)
    
    assert verdict_data['verdict'] == 'PASS', (
        f"Benchmark did not pass. "
        f"peak_err={verdict_data['rel_error']['peak_C_at_t_T']:.4f}, "
        f"var_err={verdict_data['rel_error']['variance_r2_at_t_T']:.4f}"
    )
    
    # Verify errors are within tolerance
    assert verdict_data['rel_error']['peak_C_at_t_T'] <= 0.02
    assert verdict_data['rel_error']['variance_r2_at_t_T'] <= 0.02
    
    # Clean up
    os.remove(out_file)


if __name__ == "__main__":
    test_sph_2d_gaussian_diffusion_passes()
