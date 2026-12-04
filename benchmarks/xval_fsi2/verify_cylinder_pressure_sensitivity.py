"""Compare cylinder force sensitivity against an independent weighted least-squares dual."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorsph.fsi2_turek_hron import (
    boundary_force_from_pressure,
    boundary_pressure_from_fluid_linear_exact,
    boundary_pressure_from_fluid_quadratic_exact,
    cylinder_surface_geometry,
)
from tensorsph.neighbor_search import cell_linked_pairs
from verify_fsi2_tip_developed_window import developed_state


def kernel_weights(offsets):
    x, y = offsets.T
    radius = np.hypot(x, y)
    weights = np.where(
        radius < 1.0,
        1.0 - 1.5 * radius**2 + 0.75 * radius**3,
        0.25 * (2.0 - radius) ** 3,
    )
    return weights / weights.sum()


def coefficients(offsets, quadratic):
    """Recover the intercept functional directly on the weighted design by SVD."""
    x, y = offsets.T
    weights = kernel_weights(offsets)
    root = np.sqrt(weights)
    linear = np.column_stack((np.ones_like(x), x, y))
    if quadratic:
        design = np.column_stack((linear, x * x, x * y, y * y)) * root[:, None]
        singular = np.linalg.svd(design, compute_uv=False)
        if (
            len(singular) == 6
            and singular[-1] > np.sqrt(64 * np.finfo(float).eps) * singular[0]
        ):
            return "quadratic", np.linalg.pinv(design)[0] * root
    centered = offsets - weights @ offsets
    cov = centered.T @ (weights[:, None] * centered)
    if np.linalg.det(cov) > np.sqrt(np.finfo(float).eps) * np.trace(cov) ** 2:
        return "affine", np.linalg.pinv(linear * root[:, None])[0] * root
    return "mean", weights


def measure(archive, amplification_limit=None):
    case, state = developed_state(archive, False)
    pos = state.fluid_pos
    ring, normals, arc = cylinder_surface_geometry(
        case, station_count=len(state.cylinder_particles)
    )
    h = case.h()
    n = len(ring)
    pairs = cell_linked_pairs(torch.cat((pos, ring)), 2 * h)
    result = {}
    for mode in ("linear", "quadratic_affine"):
        matrix = np.zeros((n, len(pos)))
        modes = []
        for i, point in enumerate(ring):
            offsets = (pos - point).numpy() / h
            r = np.linalg.norm(offsets, axis=1)
            active = (r > 0.0) & (r < 2.0)
            degree, weights = coefficients(offsets[active], mode == "quadratic_affine")
            if mode == "quadratic_affine" and amplification_limit is not None:
                gain = np.linalg.norm(weights, ord=1)
                if gain > amplification_limit:
                    blend = (amplification_limit - 1.0) / (gain - 1.0)
                    mean_weights = kernel_weights(offsets[active])
                    weights = mean_weights + blend * (weights - mean_weights)
            modes.append(degree)
            matrix[i, active] = weights
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-10)
        force_matrix = -arc * normals.numpy().T @ matrix
        limits = np.abs(force_matrix).sum(axis=1)
        measured = []
        for axis in (0, 1):
            noise = torch.from_numpy(np.sign(force_matrix[axis]))
            args = (pos, noise, ring, 0, n, pairs, h)
            pressure, _ = (
                boundary_pressure_from_fluid_linear_exact(*args)
                if mode == "linear"
                else boundary_pressure_from_fluid_quadratic_exact(
                    *args, affine_fallback=True, amplification_limit=amplification_limit
                )
            )
            np.testing.assert_allclose(
                pressure.numpy(), matrix @ noise.numpy(), rtol=1e-8, atol=1e-8
            )
            force = boundary_force_from_pressure(pressure, normals, arc).sum(0)
            measured.append(float(force[axis]))
        np.testing.assert_allclose(measured, limits, rtol=1e-8, atol=1e-9)
        result[mode] = dict(
            degrees=modes,
            station_gain=np.abs(matrix).sum(axis=1).tolist(),
            exact_force_bound_N_per_m=limits.tolist(),
            observed_force_N_per_m=measured,
        )
        if amplification_limit is not None and mode == "quadratic_affine":
            if np.max(np.abs(matrix).sum(axis=1)) > amplification_limit + 1e-10:
                raise ArithmeticError("station gain exceeds requested bound")
            # Dimensionless coordinates about the cylinder centre; pressures in Pa.
            centre = pos.new_tensor([case.cylinder_x, case.cylinder_y])

            def field(points):
                x, y = ((points - centre) / (case.cylinder_d / 2)).T
                return 2 + 3 * x - y + x * x + 2 * x * y - 3 * y * y

            source = field(pos)
            predicted, _ = boundary_pressure_from_fluid_quadratic_exact(
                pos,
                source,
                ring,
                0,
                n,
                pairs,
                h,
                affine_fallback=True,
                amplification_limit=amplification_limit,
            )
            np.testing.assert_allclose(
                predicted.numpy(), matrix @ source.numpy(), atol=1e-8
            )
            result[mode]["polynomial_max_error_Pa"] = float(
                (predicted - field(ring)).abs().max()
            )
    return dict(
        **(
            {"amplification_limit": amplification_limit}
            if amplification_limit is not None
            else {}
        ),
        checkpoint_s=state.time,
        stations=n,
        perturbation_bound_Pa=1.0,
        reconstruction=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--amplification-limit", type=float)
    args = parser.parse_args()
    print(
        json.dumps(
            measure(args.archive, args.amplification_limit), indent=2, allow_nan=False
        )
    )
