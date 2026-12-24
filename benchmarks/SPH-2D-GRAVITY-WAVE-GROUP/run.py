"""Run SPH-2D-GRAVITY-WAVE-GROUP benchmark.

Measures group celerity of a linear gravity wave train against the Airy
dispersion relation.  The tank uses a relaxation-zone wavemaker (waves2Foam
style) so the wave is generated smoothly without paddle kinematics; the
sponge layer at the far end absorbs the outgoing train.

Two column-integral probes record the free-surface elevation; the group
celerity is extracted from the envelope of the wave group using a Hilbert
transform.

Usage:
    python benchmarks/SPH-2D-GRAVITY-WAVE-GROUP/run.py --L 1.0 --h 0.1 \
        --json-out benchmarks/SPH-2D-GRAVITY-WAVE-GROUP/out/results.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorsph.wave_tank import (
    WaveTankConfig,
    angular_frequency,
    wave_celerity,
    run_tank,
)


def hilbert_transform(signal):
    """Compute the envelope of a signal using the Hilbert transform.

    The analytic signal z(t) = x(t) + j*H[x(t)] has envelope |z(t)|.
    """
    N = len(signal)
    # FFT
    Y = np.fft.fft(signal)
    # Create Hilbert transform filter
    h = np.zeros(N)
    h[0] = 1
    if N % 2 == 0:
        h[N // 2] = 1
        h[1:N // 2] = 2
    else:
        h[1:(N - 1) // 2] = 2
    # Apply filter and take magnitude for the envelope
    analytic = np.fft.ifft(Y * h)
    return np.abs(analytic)


def find_peaks(signal, threshold=0.01):
    """Find peaks in the signal above a threshold."""
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1] and signal[i] > threshold:
            peaks.append(i)
    return peaks


def calculate_group_celerity(probe_times, probe_signals, dx_probe):
    """Calculate group celerity from probe signals.

    Uses the Hilbert transform to extract the envelope of each probe signal,
    then matches corresponding peaks between the two probes to measure the
    group travel time.
    """
    # Get envelopes using Hilbert transform
    envelopes = [hilbert_transform(sig) for sig in probe_signals]

    # Find peaks in envelopes
    peak_indices = [find_peaks(env) for env in envelopes]

    # Match peaks between probes
    # We'll use the first few peaks
    cg_values = []
    for i in range(min(len(peak_indices[0]), len(peak_indices[1]))):
        t1 = probe_times[peak_indices[0][i]]
        t2 = probe_times[peak_indices[1][i]]
        dt = t2 - t1
        if dt > 0:
            cg = dx_probe / dt
            cg_values.append(cg)

    if cg_values:
        return np.mean(cg_values), np.std(cg_values)
    else:
        return None, None


def run_benchmark(L, h, c0, gamma, t_end, dx, json_out):
    """Run the benchmark case."""
    # Calculate derived parameters
    k = 2 * math.pi / L
    kh = k * h
    c_ref = wave_celerity(k, h)
    cg_ref = c_ref * (0.5 + kh / math.sinh(2 * kh))
    cg_over_c_ref = cg_ref / c_ref

    # Tank configuration:
    # - length = 3 wavelengths (enough room for wave development + sponge)
    # - probes at 0.5λ and 1.5λ (well within the non-sponge region)
    # - sponge_wavelengths = 0.9 (standard)
    # - c0_factor = 10.0 (standard, keeps weak-compressibility bias < 0.5%)
    # - maker = 'relaxation' (smooth wave generation)
    # - dx based on depth: dx/h = 0.02 (standard for wave tank benchmarks)
    length = 3.0 * L  # 3 wavelengths
    probe_offsets = (0.5, 1.5)  # wavelengths from paddle
    period = 2.0 * math.pi / angular_frequency(k, h)
    end_time = max(t_end, 3.0 * period)  # at least 3 periods

    config = WaveTankConfig(
        length=length,
        depth=h,
        dx=dx,
        c0_factor=c0,
        h_factor=gamma,
        maker='relaxation',
        wave_kind='regular',
        kh=kh,
        wave_height=0.01,  # Small amplitude (linear regime)
        probe_offsets=probe_offsets,
        end_time=end_time,
        sponge_wavelengths=0.9,
        hydrostatic_lattice=True,
        density_calibration=True,
        ramp_periods=0.5,  # Short ramp for faster startup
    )

    # Run simulation
    print(f"Running simulation with dx={dx:.4f} m, L/dx={L/dx:.1f}, dx/h={dx/h:.4f}")
    print(f"  Tank length = {length:.2f} m ({length/L:.1f} wavelengths)")
    print(f"  Period = {period:.4f} s, end_time = {end_time:.2f} s")
    print(f"  Probes at {probe_offsets[0]*L:.2f} m and {probe_offsets[1]*L:.2f} m")
    print(f"  Reference: c={c_ref:.6f} m/s, cg={cg_ref:.6f} m/s, cg/c={cg_over_c_ref:.6f}")

    # Run
    result = run_tank(config)

    # Extract probe data
    probe_times = result.times
    probe_signals = [list(result.probes[i]) for i in range(len(result.probe_x))]

    # Calculate group celerity
    dx_probe = result.probe_x[1] - result.probe_x[0]
    cg, cg_std = calculate_group_celerity(probe_times, probe_signals, dx_probe)

    # Calculate errors
    if cg is not None:
        rel_error_cg = abs(cg - cg_ref) / cg_ref
        rel_error_cg_over_c = abs((cg / c_ref) - cg_over_c_ref) / cg_over_c_ref
    else:
        rel_error_cg = None
        rel_error_cg_over_c = None

    # Prepare results
    results = {
        "params": {
            "L": L,
            "h": h,
            "c0": c0,
            "gamma": gamma,
            "t_end": t_end,
            "dx": dx,
            "L_over_dx": L / dx,
            "dx_over_h": dx / h,
            "tank_length": length,
            "probe_offsets": probe_offsets,
            "period": period,
            "end_time": end_time,
        },
        "reference": {
            "phase_speed_c": c_ref,
            "group_speed_cg": cg_ref,
            "group_over_phase_cg_over_c": cg_over_c_ref,
        },
        "results": {
            "group_speed_cg": cg,
            "group_speed_cg_std": cg_std,
            "group_over_phase_cg_over_c": cg / c_ref if cg is not None else None,
        },
        "errors": {
            "group_speed_cg_rel_error": rel_error_cg,
            "group_over_phase_cg_over_c_rel_error": rel_error_cg_over_c,
        },
        "tolerance": {
            "rel_tol": 0.05
        },
        "verdict": {
            "group_speed_cg": "PASS" if rel_error_cg is not None and rel_error_cg <= 0.05 else "FAIL",
            "group_over_phase_cg_over_c": "PASS" if rel_error_cg_over_c is not None and rel_error_cg_over_c <= 0.05 else "FAIL"
        },
        "simulation": {
            "steps_taken": result.steps_taken,
            "simulated_time": result.simulated_time,
            "wall_seconds": result.wall_seconds,
            "particles": int(result.final_positions.shape[0]),
            "mass_error": result.mass_error,
            "volume_error": result.volume_error,
        }
    }

    # Write results
    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(json_out, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults written to {json_out}")
    print(f"Verdict: {results['verdict']}")
    if cg is not None:
        print(f"  Group celerity: {cg:.6f} m/s (ref: {cg_ref:.6f}, error: {rel_error_cg*100:.2f}%)")
        print(f"  cg/c: {(cg/c_ref):.6f} (ref: {cg_over_c_ref:.6f}, error: {rel_error_cg_over_c*100:.2f}%)")

    return results


def main():
    parser = argparse.ArgumentParser(description='Run SPH-2D-GRAVITY-WAVE-GROUP benchmark')
    parser.add_argument('--L', type=float, default=1.0)
    parser.add_argument('--h', type=float, default=0.1)
    parser.add_argument('--c0', type=float, default=10.0)
    parser.add_argument('--gamma', type=int, default=7)
    parser.add_argument('--t_end', type=float, default=10.0)
    parser.add_argument('--dx', type=float, default=None)
    parser.add_argument('--json-out', type=str, required=True)
    args = parser.parse_args()

    # Use dx based on depth (dx/h = 0.02) as required by wave tank validation
    # The spec says L/dx = 20, but with h=0.1 m that gives dx=0.05 m = 50% of depth
    # which violates the dx/h < 0.04 constraint. Use dx/h = 0.02 instead.
    if args.dx is None:
        args.dx = 0.02 * args.h  # Standard wave tank resolution

    run_benchmark(args.L, args.h, args.c0, args.gamma, args.t_end, args.dx, args.json_out)


if __name__ == '__main__':
    main()
