"""Compare rank-adaptive pressure fits on analytic flat and curved wall fields."""

import argparse
import json
import math

import torch

import curved_surface_load_audit as audit
from tensorsph.fsi2_turek_hron import boundary_pressure_from_fluid_quadratic_exact


def measure():
    h = 0.03
    rows = []
    for ratio in (1.3, 3.0):
        dx = h / ratio
        for geometry in ("flat_wall", "closed_disk"):
            if geometry == "flat_wall":
                wall, _, _ = audit.flat_wall_stations(-0.5, 0.5, 0.0, dx)
                fluid = audit.FFA.lattice(-0.5, 0.5, 0.6 * dx, 6 * h, dx)
            else:
                centre = torch.tensor([2.0, 2.0], dtype=torch.float64)
                wall, _, _ = audit.disk_stations(
                    centre, 0.2, round(2 * math.pi * 0.2 / dx)
                )
                fluid = audit.FFA.annulus_lattice(
                    centre, 0.2 + 0.5 * dx, 0.2 + 5 * h, dx
                )
            for field, coeff in (
                ("affine", (1.0, 0.8, -0.6, 0.0, 0.0, 0.0)),
                ("quadratic", (1.0, 0.8, -0.6, 3.0, -2.0, 4.0)),
            ):
                source = audit.quadratic_field(fluid, coeff)
                exact = audit.quadratic_field(wall, coeff)
                _, pairs = audit.assemble(fluid, wall, h, source)
                errors = {}
                for label, adapt in (
                    ("kernel_fallback", False),
                    ("affine_fallback", True),
                ):
                    p, w = boundary_pressure_from_fluid_quadratic_exact(
                        fluid,
                        source,
                        wall,
                        0,
                        len(wall),
                        pairs,
                        h,
                        affine_fallback=adapt,
                    )
                    if not (w > 0).all():
                        raise ArithmeticError("missing pressure support")
                    errors[label] = float((p - exact).abs().max() / exact.abs().max())
                rows.append(
                    dict(
                        geometry=geometry,
                        h_over_dx=ratio,
                        field=field,
                        stations=len(wall),
                        maximum_relative_station_error=errors,
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(measure(), indent=2, allow_nan=False))
