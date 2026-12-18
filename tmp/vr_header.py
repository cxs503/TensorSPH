#!/usr/bin/env python3
"""BENCH-SPH-VORTEX-RING-3D: 3D Lamb-Oseen vortex ring in a triply periodic box.

Case
----
A Lamb-Oseen vortex ring of circulation Gamma=1.0 m2/s and core radius r0=0.01 m
is placed in the centre of a triply periodic 1.0 x 1.0 x 1.0 m cube (no walls, no
free surface, no gravity) and propagates by its self-induced velocity while decaying
by viscosity nu=0.01 m2/s.

Two canonical correctness targets:
  1. Ring propagation speed U_ring (axial self-induced velocity).
  2. Core radius evolution r_core(t) (viscous core growth).

Reference values (verified in the mission verification step)
------------------------------------------------------------
  * U_ring = Gamma/(4*pi*R) * (ln(8*R/r0) - 1/4)   [Lamb 1932 Sec. 103]
           = 1/(4*pi*0.1) * (ln(80) - 0.25) = 3.2882 m/s
    NOTE: the design-phase value 0.796 m/s used Gamma/(4*pi*R)*(1-exp(-R^2/r0^2)),
    which is NOT the self-induced velocity (it is just Gamma/(4*pi*R) to within
    exp(-100)); the logarithmic self-induction factor [ln(8R/r0)-1/4] ~ 4.13 was
    missing. Corrected here.
  * r_core(t) = r0 * sqrt(1 + 4*nu*t/r0^2)         [Oseen 1911]
           r_core(0.5) = 0.01*sqrt(201) = 0.14177 m  (design value 0.142 confirmed)

What this driver does
---------------------
1. re-derives both reference values inside the driver (closed form + numerical
   Biot-Savart cross-check of the self-induced velocity);
2. initialises the Lamb-Oseen vortex ring velocity field via the Biot-Savart law
   (thin-core, core-cutoff regularisation of the self-term);
3. runs the incompressible periodic ISPH solver (3-D, same operators as
   SPH-LAMB-OSEEN-3D) at two resolutions (L/dx = 20, 40);
4. measures the ring propagation speed (z-centroid of the vorticity-weighted
   cloud tracked over time) and the core radius (radial vorticity profile);
5. writes ``results.json`` and ``verdict.json`` (machine readable, zero
   hand-typing).

Everything is deterministic: the initial condition is a lattice, there is no
randomness anywhere.

    PYTHONPATH=src:. python3 benchmarks/SPH-VORTEX-RING-3D/run.py \
        --L-over-dx 20 40 --t-end 0.5 --out benchmarks/SPH-VORTEX-RING-3D/out
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import torch  # noqa: E402
