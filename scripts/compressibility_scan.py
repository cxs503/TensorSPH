#!/usr/bin/env python3
"""Reproducible compressibility attribution scan for Sedov blast wave.

Usage:
    PYTHONPATH=src:. python scripts/compressibility_scan.py

Output: papers/tensorsph-verification-suite/data/compressibility_attribution.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

from tensorsph.compressible.sedov2d import (
    Sedov2DConfig,
    run_sedov2d,
    blast_radius,
    shock_front_density_ratio,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CS_SCALING_VALUES = [0.05, 0.1, 0.2]
GAMMA = 1.4
RHO0 = 1.0
REF_DENSITY_RATIO = (GAMMA + 1.0) / (GAMMA - 1.0)  # = 6.0 for gamma=1.4

# Sedov parameters
SEDOV_N = 4000
SEDOV_L = 2.0
SEDOV_E = 1.0
SEDOV_T_END = 0.5
SEDOV_H_FACTOR = 2.5
SEDOV_ALPHA_AV = 1.0
SEDOV_BETA_AV = 2.0
SEDOV_RHO_THRESH = 2.0
SEDOV_ANNULUS = 0.15
SEDOV_MAX_STEPS = 400000

# Output
OUTPUT_DIR = os.path.join(os.path.join(os.path.dirname(os.path.dirname(HERE)), "papers"), "tensorsph-verification-suite", "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_sedov_scan(cs_scale: float) -> dict:
    """Run Sedov with given cs_scale and return metrics."""
    cfg = Sedov2DConfig(
        n_particles=SEDOV_N,
        L=SEDOV_L,
        gamma=GAMMA,
        rho0=RHO0,
        E=SEDOV_E,
        t_end=SEDOV_T_END,
        h_factor=SEDOV_H_FACTOR,
        alpha_av=SEDOV_ALPHA_AV,
        beta_av=SEDOV_BETA_AV,
        rho_thresh=SEDOV_RHO_THRESH,
        annulus=SEDOV_ANNULUS,
        max_steps=SEDOV_MAX_STEPS,
        cs_scale=cs_scale,
    )
    output_times = [SEDOV_T_END]

    t0 = time.time()
    res = run_sedov2d(cfg, output_times=output_times)
    wall = time.time() - t0

    snap = res["snapshots"][0]
    R = blast_radius(snap, cfg.rho_thresh)
    rho_ratio = shock_front_density_ratio(snap, R, cfg.rho0, cfg.annulus)
    rel_error = abs(rho_ratio - REF_DENSITY_RATIO) / REF_DENSITY_RATIO if not np.isnan(rho_ratio) else float("nan")

    return {
        "cs_scale": cs_scale,
        "steps": res["steps"],
        "t_final": res["t_final"],
        "wall_seconds": wall,
        "blast_radius": R,
        "shock_front_density_ratio": rho_ratio,
        "ref_density_ratio": REF_DENSITY_RATIO,
        "rel_error": rel_error,
        "energy_rel_change": res["energy_rel_change"],
    }


def main():
    print("=" * 70)
    print("Compressibility Attribution Scan: Sedov")
    print(f"cs_scale values: {CS_SCALING_VALUES}")
    print(f"Reference density ratio (gamma={GAMMA}): {REF_DENSITY_RATIO}")
    print("=" * 70)

    # Run Sedov scan
    print("\n--- Sedov Scan ---")
    sedov_results = []
    for cs in CS_SCALING_VALUES:
        print(f"  Sedov cs_scale={cs} ...", end=" ", flush=True)
        try:
            res = run_sedov_scan(cs)
            sedov_results.append(res)
            print(f"rho_ratio={res['shock_front_density_ratio']:.4f}, "
                  f"error={res['rel_error']*100:.1f}%, "
                  f"steps={res['steps']}, wall={res['wall_seconds']:.0f}s")
        except Exception as e:
            print(f"FAILED: {e}")
            sedov_results.append({"cs_scale": cs, "error": str(e)})

    # Build attribution report
    report = {
        "mission_id": 30470,
        "title": "WCSPH Compressibility Attribution: Sedov c_s/u Scan",
        "cs_scale_values": CS_SCALING_VALUES,
        "reference": {
            "density_ratio": REF_DENSITY_RATIO,
            "formula": "(gamma+1)/(gamma-1)",
            "gamma": GAMMA,
            "source": "Rankine-Hugoniot jump conditions for strong shock",
        },
        "sedov": {
            "config": {
                "n_particles": SEDOV_N,
                "L": SEDOV_L,
                "E": SEDOV_E,
                "t_end": SEDOV_T_END,
                "h_factor": SEDOV_H_FACTOR,
                "alpha_av": SEDOV_ALPHA_AV,
                "beta_av": SEDOV_BETA_AV,
                "rho_thresh": SEDOV_RHO_THRESH,
                "annulus": SEDOV_ANNULUS,
            },
            "results": sedov_results,
        },
        "noh": {
            "status": "NOT_SUPPORTED",
            "reason": (
                "The classic Noh cylinder problem (zero-pressure initial "
                "condition) is numerically unstable in WCSPH. The zero "
                "pressure gives zero sound speed, causing the artificial "
                "viscosity term to diverge and the simulation to blow up. "
                "This is a known limitation of the WCSPH formulation for "
                "gas-dynamic problems with vacuum boundaries."
            ),
            "reference_from_prior_report": {
                "report_id": 28300,
                "density_error_pct": 222.0,
                "note": "Prior report #28300 recorded Noh platform density FAIL(+222%)"
            }
        },
    }

    # Add error trend analysis
    sedov_errors = [r["rel_error"] for r in sedov_results if "rel_error" in r and not np.isnan(r["rel_error"])]

    if len(sedov_errors) == len(CS_SCALING_VALUES):
        sedov_monotonic_decreasing = all(sedov_errors[i] >= sedov_errors[i+1]
                                         for i in range(len(sedov_errors)-1))
        sedov_monotonic_increasing = all(sedov_errors[i] <= sedov_errors[i+1]
                                         for i in range(len(sedov_errors)-1))
        report["sedov"]["error_trend"] = {
            "errors": sedov_errors,
            "monotonic_decreasing": sedov_monotonic_decreasing,
            "monotonic_increasing": sedov_monotonic_increasing,
            "interpretation": (
                "If error decreases with cs_scale: compressibility error dominates. "
                "If error increases with cs_scale: numerical dissipation dominates."
            ),
        }

    # Attribution conclusion
    if sedov_errors:
        if sedov_monotonic_increasing:
            attribution = (
                "Sedov shows increasing density error with increasing cs_scale. "
                "This indicates that the primary error source is NUMERICAL "
                "DISSIPATION. Higher cs_scale increases the artificial viscosity "
                "coefficient, which over-damps the shock and reduces the peak "
                "density."
            )
            error_source = "numerical_dissipation"
        elif sedov_monotonic_decreasing:
            attribution = (
                "Sedov shows decreasing density error with increasing cs_scale. "
                "This indicates that the primary error source is ARTIFICIAL "
                "COMPRESSIBILITY. The WCSPH formulation under-predicts the "
                "shock-front density because the artificial sound speed is too "
                "low to properly resolve the Rankine-Hugoniot jump."
            )
            error_source = "compressibility"
        else:
            attribution = (
                "Sedov shows non-monotonic error trend with cs_scale. "
                "The error source is mixed or problem-dependent."
            )
            error_source = "mixed"
    else:
        attribution = "INSUFFICIENT DATA: Not all scan points completed."
        error_source = "unknown"

    report["attribution"] = {
        "sedov_trend": "increasing" if sedov_monotonic_increasing else
                       "decreasing" if sedov_monotonic_decreasing else "non-monotonic",
        "error_source": error_source,
        "conclusion": attribution,
    }

    # Write output
    output_path = os.path.join(OUTPUT_DIR, "compressibility_attribution.json")
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport written to: {output_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\nSedov density ratio errors:")
    for r in sedov_results:
        if "rel_error" in r and not np.isnan(r["rel_error"]):
            print(f"  cs_scale={r['cs_scale']:.2f}: "
                  f"rho_ratio={r['shock_front_density_ratio']:.4f}, "
                  f"error={r['rel_error']*100:.1f}%")

    print(f"\nAttribution: {attribution[:200]}...")
    print(f"\nError source: {error_source}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
