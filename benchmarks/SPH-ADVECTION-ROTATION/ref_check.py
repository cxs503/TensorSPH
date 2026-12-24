#!/usr/bin/env python3
"""Step-0 reference verification for BENCH-SPH-ADVECTION-ROTATION (m34972, R2).

Independently re-derives the two spec reference values WITHOUT importing any
tensorsph code (pure numpy), so the check is not circular with run.py:

  ref 1  l2_norm_of_exact_field
         c(x) = exp(-|x-xc|^2/(2 sig^2));  ||c||_L2 over the plane
         = sqrt( int int exp(-r^2/sig^2) dA )
         = sig * sqrt(pi)                               (Gaussian integral)
         with sig = 0.05  ->  0.0886226925...
         Box truncation: nearest boundary of [0,1]^2 is 6 sigma from the
         centre (0.7,0.5) -> field there = exp(-18) = 1.52e-8, so the box
         integral equals the plane integral to < 1e-7.

  ref 2  peak_of_exact_field
         max c = exp(0) = 1.0 at the centre; rigid rotation preserves it.

Outputs results/ref_check.json (machine-readable, zero transcription).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = 0.05
CENTRE = np.array([0.7, 0.5])
BOX = 1.0


def analytic_l2() -> float:
    """Closed form: sig*sqrt(pi)."""
    return SIGMA * math.sqrt(math.pi)


def numeric_l2_2d(n: int = 2048) -> float:
    """Direct 2D quadrature of c^2 over the box (cell-centred, dx^2 weight)."""
    x = (np.arange(n) + 0.5) * (BOX / n)
    X, Y = np.meshgrid(x, x, indexing="xy")
    r2 = (X - CENTRE[0]) ** 2 + (Y - CENTRE[1]) ** 2
    c2 = np.exp(-r2 / SIGMA ** 2)
    dx = BOX / n
    return float(math.sqrt(c2.sum()) * dx)


def numeric_l2_1d_product(n: int = 4096) -> float:
    """Separable identity: c^2 = g(x)g(y) with g(u)=exp(-u^2/sig^2), so
    ||c||_L2^2 = (int g du)^2 and ||c||_L2 = int g du (plane integral).
    The 1D integral is taken over [-10 sig, +10 sig] (truncation
    exp(-100) ~ 4e-44, negligible)."""
    L = 10.0 * SIGMA
    u = (np.arange(n) + 0.5) * (2.0 * L / n) - L
    g = np.exp(-u * u / SIGMA ** 2)
    dx = 2.0 * L / n
    return float(g.sum()) * dx


def boundary_field() -> float:
    """Field value at the nearest box boundary (6 sigma from centre)."""
    d = min(abs(CENTRE[0]), abs(1.0 - CENTRE[0]),
            abs(CENTRE[1]), abs(1.0 - CENTRE[1]))
    return float(math.exp(-d * d / (2.0 * SIGMA ** 2)))


def main() -> None:
    a = analytic_l2()
    n2 = numeric_l2_2d(2048)
    n1 = numeric_l2_1d_product(4096)
    peak = 1.0  # exp(0) at the centre, by definition
    spec_l2 = 0.088623
    spec_peak = 1.0

    out = {
        "sigma": SIGMA,
        "centre": CENTRE.tolist(),
        "analytic_l2_sig_sqrt_pi": a,
        "numeric_l2_2d_grid2048": n2,
        "numeric_l2_1d_product_4096": n1,
        "rel_2d_vs_analytic": abs(n2 - a) / a,
        "rel_1d_vs_analytic": abs(n1 - a) / a,
        "boundary_field_at_6sigma": boundary_field(),
        "peak_analytic": peak,
        "spec": {"l2_norm_of_exact_field": spec_l2,
                 "peak_of_exact_field": spec_peak},
        "rel_spec_l2_vs_analytic": abs(spec_l2 - a) / a,
        "rel_spec_peak_vs_analytic": abs(spec_peak - peak) / peak,
        "conclusion": (
            "spec L2 ref 0.088623 matches sig*sqrt(pi) to 5 significant "
            "digits (rel diff "
            f"{abs(spec_l2 - a) / a:.2e}); peak ref 1.0 exact. Both "
            "confirmed; no correction needed."
        ),
    }
    (HERE / "results" / "ref_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
