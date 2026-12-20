"""Opt-in numerical stabilisations for the isolated Hard-H8 dam-break run.

The production 2-D RHS has no artificial-viscosity term, while the sibling
3-D dam-break RHS does.  This module ports the same linear Monaghan term as a
runtime monkey patch.  It is disabled unless explicitly installed by the
Hard-H8 runner, so existing solver behaviour is unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch

import tensorsph.dam_break as dam_break
import tensorsph.droplet_impact as di


def _wall_density(p_wall: torch.Tensor, cfg) -> torch.Tensor:
    bulk = cfg.rho0 * cfg.sound_speed**2 / cfg.gamma
    return (cfg.rho0 * (p_wall / bulk + 1.0).pow(1.0 / cfg.gamma)).clamp_min(cfg.rho0)


@contextmanager
def artificial_viscosity(alpha: float, compression_threshold: float = 0.0, pair_scope: str = "ff"):
    """Install linear Monaghan artificial viscosity on fluid-fluid pairs.

    ``alpha`` is dimensionless.  The implementation mirrors
    ``tensorsph.dam_break_3d.rhs_3d``: only approaching pairs receive a
    non-negative viscous pressure, and wall pairs are excluded for the static
    free-slip dam-break boundary.
    """
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and nonnegative")
    if not math.isfinite(compression_threshold) or compression_threshold < 0.0:
        raise ValueError("compression_threshold must be finite and nonnegative")
    if pair_scope not in {"ff", "fw", "all"}:
        raise ValueError("pair_scope must be 'ff', 'fw', or 'all'")
    original_rhs = dam_break.rhs

    def rhs_with_av(pos, vel, mass, cfg, pairs=None, wall=None, dt=None, **kwargs):
        kwargs["split"] = True
        rho, pressure, acc, loads = original_rhs(
            pos, vel, mass, cfg, pairs=pairs, wall=wall, dt=dt, **kwargs
        )
        if alpha == 0.0:
            return rho, pressure, acc
        n = pos.shape[0]
        nw = 0 if wall is None else wall.shape[0]
        h = cfg.h_factor * cfg.dx
        if nw:
            p_wall = loads["face_pressure"]
            rho_wall = _wall_density(p_wall, cfg)
            density_all = torch.cat((rho, rho_wall))
            all_pos = torch.cat((pos, wall))
            all_mass = torch.cat((mass, di.wall_mass(cfg, nw, pos.device)))
            all_vel = torch.cat((vel, torch.zeros_like(wall)))
        else:
            density_all = rho
            all_pos, all_mass, all_vel = pos, mass, vel
        i, j = pairs.unbind(dim=1)
        delta = all_pos[i] - all_pos[j]
        distance2 = delta.square().sum(dim=1)
        _, grad_w = di.pair_kernels(delta, h)
        approaching = ((all_vel[i] - all_vel[j]) * delta).sum(dim=1).clamp_max(0.0)
        mu = h * approaching / (distance2 + 0.01 * h * h)
        rho_avg = 0.5 * (density_all[i] + density_all[j])
        pi_ij = -alpha * cfg.sound_speed * mu / rho_avg
        if compression_threshold > 0.0:
            gate = (rho_avg > cfg.rho0 * (1.0 + compression_threshold)).to(pos.dtype)
            pi_ij = pi_ij * gate
        fluid_pair = (i < n) & (j < n)
        wall_pair = (i < n) != (j < n)
        if pair_scope == "ff":
            active_pair = fluid_pair
        elif pair_scope == "fw":
            active_pair = wall_pair
        else:
            active_pair = fluid_pair | wall_pair
        pair_visc = torch.where(active_pair, pi_ij, 0.0)[:, None] * grad_w
        av = torch.zeros((n + nw, pos.shape[1]), dtype=pos.dtype, device=pos.device)
        av = av.index_add(0, i, -all_mass[j, None] * pair_visc)
        av = av.index_add(0, j, all_mass[i, None] * pair_visc)
        return rho, pressure, acc + av[:n]

    dam_break.rhs = rhs_with_av
    try:
        yield
    finally:
        dam_break.rhs = original_rhs
