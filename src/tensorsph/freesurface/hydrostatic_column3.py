"""Prepare a quiescent layered WCSPH column with an open surface and slip floor."""
import math

import numpy as np
import torch

from ..dam_break_3d import DamBreak3DConfig, _mass_3d, rhs_3d
from ..droplet_impact import hydrostatic_density


def equilibrate_periodic_column(cfg: DamBreak3DConfig, layers: int):
    """Return layer centres (m), masses (kg per particle) and residual diagnostics.

    This CPU float64 initialiser uses SciPy only for its small nonlinear solve.
    The surface datum is zero, floor height is -layers*dx and the top centre
    is held at -dx/2. The other layer centres and a common mass multiplier
    balance the native vertical pressure force against gravity. Horizontal
    periodicity removes side walls from the reference problem. Tile these
    layers into a tank before inserting the immersed geometry.
    """
    from scipy.optimize import least_squares

    if not isinstance(layers, int) or layers < 2:
        raise ValueError("layers must be an integer >= 2")
    if cfg.dx <= 0 or cfg.h_factor <= 0 or cfg.gravity <= 0:
        raise ValueError("dx, h_factor and gravity must be positive")
    dx = cfg.dx
    count = math.ceil(4 * cfg.h_factor) + 2
    width = count * dx
    lateral = (np.arange(count) + .5) * dx
    initial_levels = (np.arange(-layers, 0) + .5) * dx
    floor_layers = math.ceil(2 * cfg.h_factor)
    wall_levels = -layers * dx - (np.arange(floor_layers) + .5) * dx

    def cloud(heights):
        side, up, forward = np.meshgrid(lateral, heights, lateral, indexing="ij")
        points = np.stack((forward, up, side), axis=-1).reshape(-1, 3)
        return torch.from_numpy(points)

    wall = cloud(wall_levels)
    reference_mass = _mass_3d(dx, cfg.h_factor, cfg.rho0, cfg.density_calibration, cfg.kernel_3d)

    def layer_fields(parameters):
        heights = initial_levels.copy()
        heights[:-1] += dx * parameters[:-1]
        density = hydrostatic_density(torch.from_numpy(heights), cfg, surface=0.)
        mass = density * (reference_mass / cfg.rho0) * parameters[-1]
        return heights, mass

    def imbalance(parameters):
        heights, masses = layer_fields(parameters)
        positions = cloud(heights)
        mass = masses[None, :, None].expand(count, -1, count).reshape(-1)
        _, _, acceleration = rhs_3d(
            positions, torch.zeros_like(positions), mass, cfg, wall=wall, periodic_box=(width, 0., width)
        )
        vertical = acceleration[:, 1].reshape(count, layers, count)
        return vertical.mean((0, 2)).numpy() / cfg.gravity

    start = np.r_[np.zeros(layers - 1), 1.]
    before = imbalance(start)
    # Keep centres inside their original layers and bound the common scale.
    lower = np.r_[np.full(layers - 1, -.48), .82]
    upper = np.r_[np.full(layers - 1, .48), 1.18]
    result = least_squares(imbalance, start, bounds=(lower, upper), xtol=1.e-13,
                           ftol=1.e-13, gtol=1.e-12, max_nfev=120)
    heights, masses = layer_fields(result.x)
    after = imbalance(result.x)
    if not np.all(np.isfinite(after)) or np.max(np.abs(after)) > 1.e-5 or np.any(np.diff(heights) <= 0):
        raise RuntimeError(f"could not balance column; vertical acceleration / g = {after}")
    return heights, masses.numpy(), {
        "z_m": heights.tolist(), "mass_per_particle_kg": masses.tolist(),
        "mass_scale": float(result.x[-1]), "layer_count": layers,
        "initial_max_accel_m_s2": float(np.max(np.abs(before)) * cfg.gravity),
        "final_max_accel_m_s2": float(np.max(np.abs(after)) * cfg.gravity),
        "force_evaluations": result.nfev,
    }
