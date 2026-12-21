"""Two independent derivations of the exact initial mechanical energy E0.

1. Analytic: E_p = rho g * integral over the column of y dA
   = rho g * a * (2a)^2 / 2 = 2 rho g a^3 (column at rest, E_k = 0).
2. Numeric: 15-point Gauss-Legendre quadrature of the same integral.
3. Discrete: the benchmark's own particle sum at t = 0 (from the run JSON).
"""
import json

import numpy as np


def analytic(a=0.2, rho0=1000.0, g=9.81):
    return 2.0 * rho0 * g * a ** 3


def numeric(a=0.2, rho0=1000.0, g=9.81, n=32):
    # Gauss-Legendre nodes on [0, a] x [0, 2a], weight rho g y per unit depth
    x, wx = np.polynomial.legendre.leggauss(n)
    y, wy = np.polynomial.legendre.leggauss(n)
    x = 0.5 * a * (x + 1)
    wx = 0.5 * a * wx
    y = a * (y + 1)          # [0, 2a]
    wy = a * wy
    total = 0.0
    for i in range(n):
        for j in range(n):
            total += wx[i] * wy[j] * rho0 * g * y[j]
    return total


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-json", default=None,
                        help="benchmark results.json with E0_discrete_over_exact")
    args = parser.parse_args()
    e_analytic = analytic()
    e_numeric = numeric()
    print(f"analytic  E0 = 2 rho g a^3        = {e_analytic:.6f} J/m")
    print(f"numeric   Gauss-Legendre (n=32)  = {e_numeric:.6f} J/m "
          f"(rel diff {abs(e_numeric-e_analytic)/e_analytic:.2e})")
    if args.run_json:
        d = json.load(open(args.run_json))
        r = d["results"][0]
        print(f"discrete  particle sum at t=0    = {r['E0_discrete_J_per_m']:.6f} J/m "
              f"(rel diff {r['E0_discrete_over_exact']-1:.2e})")
