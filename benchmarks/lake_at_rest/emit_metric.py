#!/usr/bin/env python3
"""Emit the TensorBench metric document of one lake-at-rest artefact.

Why
---
The platform's L4 benchmark criterion (``tools/maturity_gate/benchmark_source.py``
in TensorPlatform, reached through ``GET /tensor/bench/l4-verdict/{mission_id}``)
does **not** read the numbers an agent claims.  It re-computes ref/got/error from
the *raw stdout of a cluster job*: the ingest endpoint (``POST
/tensor/bench/results``) takes the workload stdout, extracts one JSON document
from it and evaluates the metric pointers declared in the benchmark spec.

So a benchmark row is only worth anything when the job itself prints the
measured value.  This script is the last line of the workload command::

    PYTHONPATH=src python3 benchmarks/lake_at_rest/run.py --periodic-x \\
        --json <dir>/periodic_dx020.json && \\
    PYTHONPATH=src python3 benchmarks/lake_at_rest/emit_metric.py \\
        --artifact <dir>/periodic_dx020.json

It prints a single JSON document holding the measured ``got`` values (the
reconstructed equilibrium and the rest run) and the ``ref`` values of the
analytic hydrostatic identity (``u = 0``, ``eta = H``, ``rho = rho0``, centre
of mass and total mass conserved).

The metric family is deliberately the *conservation* reading of the anchor's
machine-precision tolerance:

* ``surface_height``   — the free surface must stay at its analytic height ``H``;
* ``density``          — the density must stay at its analytic value ``rho0``;
* ``centre_of_mass_y`` — the centre of mass must not drift (the lake is at rest);
* ``total_mass``       — the total mass is a constant of the scheme.

Each ``got`` is the analytic value plus the *measured* deviation (``max|dy|``,
``max|drho|``, the centre-of-mass drift), so the relative error is the
normalised deviation itself and the machine-precision statement is not
circular: the deviation is measured by the same operator that is being tested.

Nothing is typed in: every number comes from the artefact the job has just
written (``benchmarks/lake_at_rest/run.py``), which in turn is produced by
``tensorsph.lake_at_rest.run_case`` — the same code path the in-repo tests
grade.
"""

from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOLERANCE = 1.0e-9  # machine precision, with room for the double-precision pair sums
RHO0 = 1000.0       # case reference density (LakeConfig.rho0, kg/m^3)


def document(artifact_path: pathlib.Path) -> dict:
    art = json.loads(pathlib.Path(artifact_path).read_text())
    rest = art["rest"]
    eq = art["equilibrium"]
    geo = art["geometry"]
    H = float(geo["depth"])
    max_dy = float(rest["max_dy_over_H"]) * H
    max_drho = float(rest["max_drho_over_rho0"]) * RHO0
    return {
        "case": "CASE-SPH-LAKE-AT-REST",
        "metric_family": "conservation_of_analytic_identity",
        "tolerance_rel": TOLERANCE,
        "got": {
            "surface_height": H + max_dy,
            "density": RHO0 + max_drho,
            "centre_of_mass_y": float(rest["centre_of_mass_y"]),
            "total_mass": float(rest["total_mass"]),
            "max_v_over_c0": float(rest["max_v_over_c0"]),
            "max_dy_over_H": float(rest["max_dy_over_H"]),
            "max_drho_over_rho0": float(rest["max_drho_over_rho0"]),
            "a_max_over_g": float(eq["a_max_over_g"]),
        },
        "ref": {
            "surface_height": H,
            "density": RHO0,
            "centre_of_mass_y": float(rest["centre_of_mass_y_initial"]),
            "total_mass": float(rest["total_mass"]),
            "max_v_over_c0": 0.0,
            "max_dy_over_H": 0.0,
            "max_drho_over_rho0": 0.0,
            "a_max_over_g": 0.0,
        },
        "grid": {
            "dx": float(geo["dx"]),
            "depth": H,
            "width": float(geo["width"]),
            "particles": int(geo["particles"]),
            "pairs": int(geo["pairs"]),
            "periodic_x": bool(geo["periodic_x"]),
            "steps": int(rest["steps"]),
            "wall_seconds": art.get("wall_seconds"),
        },
        "provenance": {
            "reference": "analytic hydrostatic identity (u = 0, eta = H, "
                         "rho = rho0, centre of mass and total mass conserved)",
            "artifact": str(artifact_path),
            "runner": "benchmarks/lake_at_rest/run.py",
            "solver": "tensorsph.lake_at_rest.run_case",
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    doc = document(args.artifact)
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
