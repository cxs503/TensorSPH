"""Eulerian SPH pressure perturbations on two fixed 3-D particle blocks.

This experiment uses a single-valued linearised surface and a prescribed
distributed displacement. It does not track splashes or particle transport.
"""

from __future__ import annotations

import math
from itertools import product

import torch

from ..threed.kernel3 import wendland_c2_gradient


def _stencil(tensor):
    # In units of particle spacing. Recover the exact first derivative
    # of affine fields on the compact, symmetric 18-neighbour support.
    points = [
        (x, y, z) for x, y, z in product((-1, 0, 1), repeat=3) if 0 < x * x + y * y + z * z <= 2
    ]
    delta = tensor.new_tensor(points)
    grad = wendland_c2_gradient(-delta, 0.85)
    grad = grad / (grad[:, 0] * delta[:, 0]).sum()
    lap = 2 * (grad * delta).sum(1) / delta.square().sum(1)
    return points, grad, lap


def _exchange(fine, deep):
    _, _, ny, nx = fine.shape
    down = fine[:, :2].reshape(4, 2, ny // 2, 2, nx // 2, 2).mean((1, 3, 5))
    top = deep[:, -1]
    # Fine centres are +/- 1/4 coarse pitch from coarse centres.
    top = torch.stack([0.75 * top + 0.25 * top.roll(sign, -1) for sign in (1, -1)], -1)
    top = top.flatten(-2)
    rows = []
    for sign, edge in [(1, 0), (-1, -1)]:
        other = top.roll(sign, -2)
        other[:, edge] = top[:, edge]
        other[1, edge] *= -1
        rows.append(0.75 * top + 0.25 * other)
    up = torch.stack(rows, 2).flatten(1, 2)
    return (fine[:, 0] + 2 * up) / 3, down


def _rhs(q, bottom, top, spacing, flow, drive, c, delta, drag, source, stencil):
    if bottom is None:
        bottom = q[:, 0].clone()
        bottom[2] *= -1
    full = torch.cat((bottom[:, None], q, top[:, None]), 1)
    full = torch.cat((full[:, :, :1], full, full[:, :, -1:]), 2)
    full[:, :, 0] *= q.new_tensor([1, -1, 1, 1])[:, None, None]
    full[:, :, -1] *= q.new_tensor([1, -1, 1, 1])[:, None, None]
    points, grad, lap = stencil
    _, nz, ny, _ = q.shape
    differences = torch.stack(
        [full[:, 1 + z : 1 + z + nz, 1 + y : 1 + y + ny].roll(-x, -1) - q for x, y, z in points]
    )
    derivative = torch.einsum("ni,nczyx->iczyx", grad, differences) / spacing
    diffusion = torch.einsum("n,nczyx->czyx", lap, differences) / spacing
    div = sum(derivative[j, j] for j in range(3))
    result = delta * c * diffusion - drag * q
    result[:3] -= torch.einsum("izyx,iczyx->czyx", q[:3], derivative[:, :3]) + div * q[:3]
    result[:3] -= c * derivative[:, 3]
    result[3] -= c * (div - flow * source)
    result[0] += drive + drag * flow
    return result


@torch.no_grad()
def surface_response(
    volume,
    initial,
    *,
    dx,
    dt,
    steps,
    speed,
    lower_layers=0,
    sound_speed=40.0,
    delta=0.02,
    sponge=True,
    save_every=1,
):
    """Return eta [frames,ny,nx] in metres, first sample at save_every*dt.

    Float volume [nz,ny,nx] contains the fine particle displaced fractions.
    The top layer is at -dx/2 and initial [ny,nx] is the height above zero.
    Both levels use the same time step. The lower spacing is 2*dx. A smooth
    four-second ramp brings the stream to -speed in x. SI units. The optional
    sponge relaxes the 8 m end strips of an x-periodic tank. delta is the
    dimensionless diffusion strength, applied to both pressure and velocity.
    """
    if volume.ndim != 3 or volume.shape[-2:] != initial.shape or min(volume.shape) < 2:
        raise ValueError("need (nz,ny,nx) and (ny,nx), each size >= 2")
    if (
        volume.dtype not in (torch.float32, torch.float64)
        or initial.dtype != volume.dtype
        or initial.device != volume.device
    ):
        raise ValueError("use matching float32 or float64 tensors on one device")
    if (
        any(type(i) is not int for i in (steps, lower_layers, save_every))
        or lower_layers < 0
        or save_every < 1
        or steps < save_every
        or steps % save_every
    ):
        raise ValueError("invalid count or frame stride")
    c = sound_speed
    if (
        not all(math.isfinite(v) for v in (dx, dt, c, speed, delta))
        or min(dx, dt, c) <= 0
        or not 0 <= speed <= 0.2 * c
        or c * dt / dx > 0.35
        or not 0 < delta <= 0.08
    ):
        raise ValueError("check scales, 0 <= U/c <= .2, c dt/dx <= .35 and 0 < delta <= .08")
    if not torch.isfinite(initial).all() or not ((volume >= 0) & (volume <= 1)).all():
        raise ValueError("invalid surface or displaced volume")
    _, ny, nx = volume.shape
    if lower_layers and (min(nx, ny) < 4 or ny % 2 or nx % 2):
        raise ValueError("2:1 coupling requires even span/length >= 4")

    def ramp(i):
        t = min(i * dt / 4, 1.0)
        return -speed * t * t * (3 - 2 * t)

    def damping(n, d):
        x = torch.arange(n, device=volume.device, dtype=volume.dtype) + 0.5
        return 18 * (1 - torch.minimum(x, n - x) * d / 8).clamp_min(0).square() if sponge else 0.0

    def state(nz, eta):
        q = volume.new_zeros((4, nz, *eta.shape))
        q[3] = 9.81 * eta / c
        return q

    stencil = _stencil(volume)
    eta = initial
    fine = state(len(volume), eta)
    drag = damping(nx, dx)
    source = (volume.roll(-1, -1) - volume.roll(1, -1)) / (2 * dx)
    if lower_layers:
        deep = state(lower_layers, eta.reshape(ny // 2, 2, nx // 2, 2).mean((1, 3)))
        deep_drag = damping(nx // 2, 2 * dx)
    frames = []
    for t in range(steps):
        drive = (ramp(t + 1) - ramp(t)) / dt
        f0, e0 = fine, eta
        if lower_layers:
            d0 = deep
        for stage in (0, 1):
            flow = ramp(t + stage)
            bottom = None
            if lower_layers:
                bottom, lid = _exchange(fine, deep)
                deep = deep + dt * _rhs(
                    deep, None, lid, 2 * dx, flow, drive, c, delta, deep_drag, 0.0, stencil
                )
            # Linear normal velocity continuation, tangential free slip
            # and antisymmetric pressure relative to rho g eta.
            top = fine[:, -1].clone()
            top[2] = 2 * fine[2, -1] - fine[2, -2]
            top[3] = 2 * 9.81 * eta / c - fine[3, -1]
            w = 0.5 * (top[2] + fine[2, -1])
            fine = fine + dt * _rhs(
                fine, bottom, top, dx, flow, drive, c, delta, drag, source, stencil
            )
            eta = eta + dt * (w - flow * (eta.roll(-1, -1) - eta) / dx - drag * eta)
        fine = 0.5 * (fine + f0)
        eta = 0.5 * (eta + e0)
        if lower_layers:
            deep = 0.5 * (deep + d0)
        if (t + 1) % save_every == 0:
            frames.append(eta)
    result = torch.stack(frames)
    if (
        not torch.isfinite(result).all()
        or not torch.isfinite(fine).all()
        or (lower_layers and not torch.isfinite(deep).all())
    ):
        raise FloatingPointError("unstable surface response")
    return result
