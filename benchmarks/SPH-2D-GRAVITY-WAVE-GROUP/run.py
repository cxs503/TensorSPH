"""Run SPH-2D-GRAVITY-WAVE-GROUP benchmark.

Generates a finite wave group (a packet of linear gravity waves with a
raised-cosine amplitude envelope) in a finite-depth channel and measures the
group celerity by tracking the envelope-peak position over time.  The result
is compared to the Airy group celerity

    c_g = c (1/2 + k h / sinh(2 k h)),   c = sqrt(g/k tanh(k h)),

(Dean & Dalrymple 1991, *Water Wave Mechanics*, Sec. 4.7).

The phase speed is also measured from a probe zero-crossing period as a
secondary diagnostic.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorsph.wave_flume import (
    WaveFlumeConfig,
    run_case,
    envelope_peak_position,
)


def airy_phase_speed(L: float, h: float, g: float = 9.81) -> float:
    """Airy phase speed c = sqrt(g/k tanh(kh)) for wavelength L and depth h."""
    k = 2.0 * math.pi / L
    return math.sqrt(g / k * math.tanh(k * h))


def airy_group_speed(c: float, k: float, h: float) -> float:
    """Airy group speed c_g = c * (0.5 + kh / sinh(2kh))."""
    kh = k * h
    return c * (0.5 + kh / math.sinh(2.0 * kh))


def measure_phase_speed(probe_times: list, probe_eta: list, L: float) -> float:
    """Estimate phase speed from the probe time series using zero-crossing."""
    crossings = []
    for i in range(1, len(probe_eta)):
        if probe_eta[i - 1] * probe_eta[i] < 0:
            t_cross = probe_times[i - 1] + (probe_times[i] - probe_times[i - 1]) * probe_eta[i - 1] / (probe_eta[i - 1] - probe_eta[i])
            crossings.append(t_cross)
    if len(crossings) < 2:
        return float("nan")
    periods = [crossings[i + 1] - crossings[i] for i in range(len(crossings) - 1)]
    avg_period = sum(periods) / len(periods)
    k = 2.0 * math.pi / L
    omega_measured = 2.0 * math.pi / avg_period
    return omega_measured / k


def fit_group_speed(times: list, peaks: list) -> tuple:
    """Linear least-squares fit of peak position vs time -> (slope, intercept, n)."""
    n = len(times)
    if n < 3:
        return float("nan"), float("nan"), n
    tm = sum(times) / n
    pm = sum(peaks) / n
    sxx = sum((t - tm) ** 2 for t in times)
    sxy = sum((t - tm) * (p - pm) for t, p in zip(times, peaks))
    if sxx == 0.0:
        return float("nan"), float("nan"), n
    slope = sxy / sxx
    intercept = pm - slope * tm
    return slope, intercept, n


def run_single_resolution(L: float, h: float, dx: float, t_end: float,
                          g: float = 9.81, c0: float = 20.0,
                          group_periods: float = 3.0) -> dict:
    """Run one resolution and return results."""
    c_theory = airy_phase_speed(L, h, g)
    T_theory = L / c_theory
    k = 2.0 * math.pi / L
    cg_theory = airy_group_speed(c_theory, k, h)

    # Flume geometry: long enough for the group to propagate without hitting
    # the sponge; sponge at least half a wavelength.
    flume_length = 4.0 * L
    sponge_length = 1.0 * L
    wave_height = 0.01  # H = 0.01 m, H/h = 0.1 (linear regime edge)
    # (validation requires H/dx >= 2, so H >= 2*dx = 0.01 for dx=0.005)

    # Snapshots for envelope tracking: every 0.1 s over the tracking window.
    duration = group_periods * T_theory
    track_start = duration * 0.6  # after the envelope peak has left the paddle
    track_end = t_end * 0.95
    snap_times = []
    t = track_start
    while t < track_end:
        snap_times.append(t)
        t += 0.1

    cfg = WaveFlumeConfig(
        flume_length=flume_length,
        depth=h,
        wave_type="group",
        wave_height=wave_height,
        wave_period=T_theory,
        group_periods=group_periods,
        dx=dx,
        sound_speed=c0,
        dt=4.0e-4,
        steps=int(t_end / 4.0e-4),
        output_every=100,
        sponge_length=sponge_length,
        sponge_strength=4.0,
        probes=(1.5 * L, 2.5 * L),
        settle_time=0.5 * T_theory,
        viscosity=0.01,
    )

    run = run_case(cfg, duration_s=t_end, snapshot_times=snap_times)

    # --- Envelope peak tracking -> group celerity -------------------------
    peak_times = []
    peak_positions = []
    for (t_snap, pos_snap, vel_snap), (t_prof, x_prof, eta_prof) in zip(
            run.snapshots, run.profiles):
        xp = envelope_peak_position(x_prof, eta_prof, L)
        if math.isfinite(xp):
            peak_times.append(t_prof)
            peak_positions.append(xp)

    cg_measured, cg_intercept, n_peaks = fit_group_speed(peak_times, peak_positions)

    # --- Phase speed from probe zero-crossings ----------------------------
    probe_x = run.probe_x[0]
    probe_eta = run.probe_eta[0]
    probe_times = run.times
    c_measured = measure_phase_speed(probe_times, probe_eta, L)

    rel_error_cg = abs(cg_measured - cg_theory) / cg_theory if math.isfinite(cg_measured) else float("nan")
    rel_error_c = abs(c_measured - c_theory) / c_theory if math.isfinite(c_measured) else float("nan")

    return {
        "dx": dx,
        "L_over_dx": L / dx,
        "depth_over_dx": h / dx,
        "cg_measured": cg_measured,
        "cg_theory": cg_theory,
        "rel_error_cg": rel_error_cg,
        "c_measured": c_measured,
        "c_theory": c_theory,
        "rel_error_c": rel_error_c,
        "n_peaks": n_peaks,
        "peak_times": peak_times,
        "peak_positions": peak_positions,
        "simulated_time": run.simulated_time,
        "steps_taken": run.steps_taken,
        "particle_count": run.config["particle_count"],
        "max_speed": run.max_speed,
        "escaped": run.escaped,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=float, default=1.0)
    parser.add_argument("--h", type=float, default=0.1)
    parser.add_argument("--g", type=float, default=9.81)
    parser.add_argument("--c0", type=float, default=20.0)
    parser.add_argument("--t-end", type=float, default=4.0)
    parser.add_argument("--group-periods", type=float, default=3.0)
    parser.add_argument("--json-out", type=str,
                        default="benchmarks/SPH-2D-GRAVITY-WAVE-GROUP/out/results.json")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)

    # Resolutions: the solver requires depth/dx >= 6 and wave_height/dx >= 2.
    # For h=0.1, H=0.01: dx <= H/2 = 0.005 -> L/dx >= 200.
    # We use L/dx = 200 and 400.
    results = []
    for L_over_dx in [200, 400]:
        dx = args.L / L_over_dx
        print(f"Running L/dx={L_over_dx} (dx={dx:.5f} m)...", flush=True)
        res = run_single_resolution(args.L, args.h, dx, args.t_end,
                                    args.g, args.c0, args.group_periods)
        results.append(res)
        print(f"  cg_measured={res['cg_measured']:.6f} m/s, "
              f"cg_theory={res['cg_theory']:.6f} m/s, "
              f"rel_error={res['rel_error_cg']:.4%}", flush=True)
        print(f"  c_measured={res['c_measured']:.6f} m/s, "
              f"c_theory={res['c_theory']:.6f} m/s, "
              f"rel_error={res['rel_error_c']:.4%}", flush=True)

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
