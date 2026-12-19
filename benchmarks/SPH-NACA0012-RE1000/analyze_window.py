"""Statistics of the SPH-NACA0012-RE1000 force history.

Reads ``force_history.npz`` (t, Cl, Cd sampled every step in the measurement
window) and reports the mean, fluctuation, half-window means, integrated
autocorrelation time and the resulting standard error of the mean, plus the
averaging-window sensitivity (mean over the last f% of the window).

    PYTHONPATH=src:. python benchmarks/SPH-NACA0012-RE1000/analyze_window.py \
        --dir benchmarks/SPH-NACA0012-RE1000/out_driver
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def stats(t: np.ndarray, x: np.ndarray) -> dict:
    n = x.size
    mean = float(x.mean())
    std = float(x.std(ddof=0))
    dt = float(np.mean(np.diff(t)))
    xc = x - mean
    var = float((xc * xc).mean())
    if var <= 0.0:
        tau = 0.0
    else:
        # integrated autocorrelation time (first zero-crossing truncated)
        acf = np.correlate(xc, xc, mode="full")[n - 1:] / (var * n)
        k = 1
        while k < n and acf[k] > 0.0:
            k += 1
        tau = float(1.0 + 2.0 * acf[1:k].sum()) * dt
    n_eff = max(1.0, float(t[-1] - t[0] + dt) / tau) if tau > 0 else float(n)
    se = std / np.sqrt(n_eff)
    half = n // 2
    return {
        "n_samples": int(n),
        "t_start": float(t[0]),
        "t_end": float(t[-1]),
        "mean": mean,
        "std": std,
        "min": float(x.min()),
        "max": float(x.max()),
        "first_half_mean": float(x[:half].mean()),
        "second_half_mean": float(x[half:].mean()),
        "half_window_rel_diff": float(abs(x[half:].mean() - x[:half].mean())
                                      / max(abs(mean), 1e-12)),
        "dt": dt,
        "integrated_autocorr_time_s": tau,
        "n_effective_samples": n_eff,
        "se_of_mean": float(se),
        "se_over_mean": float(se / max(abs(mean), 1e-12)),
    }


def window_sensitivity(t: np.ndarray, x: np.ndarray,
                       fracs=(0.2, 0.4, 0.6, 0.8, 1.0)) -> list:
    out = []
    for fr in fracs:
        k = max(1, int(round(fr * x.size)))
        out.append({"fraction": float(fr), "mean": float(x[-k:].mean())})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = np.load(Path(args.dir) / "force_history.npz")
    t, cl, cd = d["t"], d["Cl"], d["Cd"]
    res = {
        "Cl": stats(t, cl),
        "Cd": stats(t, cd),
        "Cl_window_sensitivity": window_sensitivity(t, cl),
        "Cd_window_sensitivity": window_sensitivity(t, cd),
        "window_duration_s": float(t[-1] - t[0]),
    }
    out = Path(args.dir) / "window_stats.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
