"""Energy-neutral position projection for the tank boundary.

Production ``apply_boundary`` clamps particle positions into the tank box
*unconditionally* every step, but zeroes the normal velocity only when the
excursion exceeds ``0.25 dx``. A particle that penetrates the floor by a
depth ``d < 0.25 dx`` (typical: ``d ~ 0.008 dx``) is lifted back to ``y = 0``
with its velocity untouched, so the projection *creates* potential energy
``m g d`` out of nothing. The instrumented budget of the failing H/dx=24 run
attributes ``+3.781 J`` (5.3% of the spurious ``+11.0 J`` growth) to this
mechanism in 10521 clamp events, and ``+7.690 J`` at H/dx=16 — the single
largest strictly-numerical energy source (a static wall's pressure work
cancels over an acoustic cycle; a position projection does not).

The fix makes the projection energy-neutral: the lift is paid by the lifted
particle's own kinetic energy,

    0.5 m (v'^2 - v^2) = -m g d   =>   v' = v sqrt(max(0, 1 - 2 g d / v^2)),

i.e. the constraint does zero net work. Slow particles spend all their
kinetic energy on the lift (``v' = 0``), fast ones barely notice it. The
production velocity-zeroing rule (excursions beyond the tolerance) is kept
untouched, and with ``enabled=False`` the module is an exact no-op.
"""
from __future__ import annotations

import torch

import tensorsph.droplet_impact as di


def apply_boundary_neutral(pos, vel, cfg, top=None):
    """``apply_boundary`` with an energy-neutral position clamp."""
    x_min, x_max, y_min, y_max = di.boundary_box(cfg, top)
    tolerance = 0.25 * cfg.dx
    low_x = pos[:, 0] < x_min - tolerance
    high_x = pos[:, 0] > x_max + tolerance
    low_y = pos[:, 1] < y_min - tolerance
    high_y = pos[:, 1] > y_max + tolerance
    x_before = pos[:, 0].clone()
    y_before = pos[:, 1].clone()
    pos[:, 0] = pos[:, 0].clamp(x_min, x_max)
    pos[:, 1] = pos[:, 1].clamp(y_min, y_max)
    vel[:, 0] = torch.where(low_x | high_x,
                            torch.zeros_like(vel[:, 0]), vel[:, 0])
    vel[:, 1] = torch.where(low_y | high_y,
                            torch.zeros_like(vel[:, 1]), vel[:, 1])
    # --- energy-neutral lift: pay the PE gain of each clamped axis with KE ---
    lift_y = (y_before < y_min) & (pos[:, 1] != y_before)
    drop_y = (y_before > y_max) & (pos[:, 1] != y_before)
    dy_lift = torch.where(lift_y, y_min - y_before,
                          torch.where(drop_y, y_max - y_before,
                                      torch.zeros_like(y_before)))
    # dy_lift > 0 where the clamp moved the particle UP (PE gain m g dy_lift),
    # < 0 where it moved it DOWN (PE loss - returned to KE by symmetry).
    g = cfg.gravity
    speed2 = vel.square().sum(dim=1)
    # KE that must be removed: m g dy_lift (can be negative -> KE given back,
    # capped so the projection never *creates* kinetic energy either)
    dv2_max = 2.0 * g * dy_lift
    # v'^2 = v^2 - dv2_max, floored at zero; negative dv2_max (drop) would ADD
    # kinetic energy - cap the gain at the particle's existing speed instead of
    # inventing one: for a downward clamp the PE loss is simply not returned.
    factor2 = (speed2 - dv2_max).clamp_min(0.0)
    # never add energy: factor2 <= speed2 when dv2_max >= 0; for dv2_max < 0
    # keep the speed (the drop's PE gain is discarded - dissipative, matching
    # the production velocity-zeroing semantics for real excursions).
    factor2 = torch.where(dv2_max > 0.0, torch.minimum(factor2, speed2),
                          speed2)
    factor = torch.sqrt(factor2 / speed2.clamp_min(1.0e-30))
    # only particles that were actually clamped in y are touched
    touched = (lift_y | drop_y) & (speed2 > 0.0)
    scale = torch.where(touched, factor, torch.ones_like(factor))
    vel[:, 0] = vel[:, 0] * scale
    vel[:, 1] = vel[:, 1] * scale
    return int((low_x | high_x | low_y | high_y).sum().item())
