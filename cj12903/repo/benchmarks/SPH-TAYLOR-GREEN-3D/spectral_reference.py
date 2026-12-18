#!/usr/bin/env python3
"""Independent pseudo-spectral reference for the 3-D Taylor-Green vortex.

Why this file exists
--------------------
The case reference of ``SPH-TAYLOR-GREEN-3D`` is the **linearised** solution
``u = u0 exp(-3 nu t)``: the Laplacian eigenvalue of the ``(1,1,1)`` mode is
``-(1 + 1 + 1) = -3``.  That is the classical Taylor & Green (1937) statement
and it is what the SPH benchmark measures against -- but in *three* dimensions
the convective term is not a pure gradient, so ``exp(-3 nu t)`` is the
leading-order solution of the full Navier-Stokes problem, not an exact one.

This script therefore solves the *same initial-value problem* with a completely
different method -- a pseudo-spectral (Fourier) vorticity solver with 2/3
dealiasing and an IMEX time step -- so that the report can separate

* the **physics correction** ``|3 nu - rate_NS| / 3 nu`` (nonlinearity), and
* the **discretisation error** ``|rate_SPH - rate_NS| / 3 nu`` (the solver).

The code is deliberately small and self-contained: it does not import
``tensorsph`` at all, so it cannot inherit a bug from the solver it checks.

Method
------
Vorticity-stream function form on a periodic box of side ``2 pi``:

    omega = curl(u),   psi = -laplacian^-1 (omega),   u = curl(psi)

    d(omega)/dt = omega x u + nu laplacian(u)          (IMEX: viscous implicit)

``omega x u`` is evaluated on the grid with the 2/3 rule applied to the
non-linear product, and the viscous term is treated with an exponential
integrator, so the time step is limited by the (very mild) advective CFL only.

Self-validation
---------------
Two checks are run before the case is trusted, and both are written into the
output JSON:

``linear_check``
    the double-shear field ``u_x = sin y sin z`` has a *vanishing* convective
    term, so its exact decay rate is ``2 nu``; the solver must reproduce it.
``tg2d_check``
    the two-dimensional Taylor-Green field ``(sin x cos y, -cos x sin y)``
    (z-invariant) has a convective term that is a pure gradient, so its exact
    decay rate is also ``2 nu``; this exercises the non-linear branch of the
    code, which the linear check does not.

Usage
-----
    python benchmarks/SPH-TAYLOR-GREEN-3D/spectral_reference.py \
        --out benchmarks/SPH-TAYLOR-GREEN-3D/spectral_reference.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def wavenumbers(n: int) -> np.ndarray:
    """Integer wavenumbers of an ``n``-point periodic grid on ``[0, 2 pi)``."""
    # ``fftfreq(n, d=1/n)`` already returns the integer wavenumbers
    # ``k = 2 pi m / L`` for a box of side ``L = 2 pi``.
    return np.fft.fftfreq(n, d=1.0 / n)


def spectral_run(field: np.ndarray, nu: float, t_end: float, dt: float,
                 dealias: bool = True) -> dict:
    """Integrate a vorticity field with the pseudo-spectral IMEX scheme.

    ``field`` is the initial vorticity ``(omega_x, omega_y, omega_z)`` on an
    ``n^3`` grid.  Returns the amplitude history of the *velocity* field.
    """
    n = field.shape[1]
    k = wavenumbers(n)
    # the component axis is axis 0, so the wavenumber axes are broadcast with a
    # leading singleton: (1, n, 1, 1) against a (3, n, n, n) field.
    kx = k[:, None, None][None, :, :, :]
    ky = k[None, :, None][None, :, :, :]
    kz = k[None, None, :][None, :, :, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2

    cut = n / 3.0
    mask = ((np.abs(kx) <= cut) & (np.abs(ky) <= cut) & (np.abs(kz) <= cut))[0]

    omega_hat = np.fft.fftn(field, axes=(1, 2, 3))

    times: list[float] = []
    amplitudes: list[float] = []
    mean_velocities: list[list[float]] = []

    steps = int(math.ceil(t_end / dt))
    for step in range(steps + 1):
        t = step * dt
        psi_hat = np.where(k2 > 0.0, omega_hat / np.where(k2 > 0.0, k2, 1.0), 0.0)
        # u = curl(psi)  ->  u_hat = i k x psi_hat  (a cross product, not a
        # component-wise derivative)
        u_hat = np.empty_like(psi_hat)
        u_hat[0] = 1j * (ky[0] * psi_hat[2] - kz[0] * psi_hat[1])
        u_hat[1] = 1j * (kz[0] * psi_hat[0] - kx[0] * psi_hat[2])
        u_hat[2] = 1j * (kx[0] * psi_hat[1] - ky[0] * psi_hat[0])
        vel = np.real(np.fft.ifftn(u_hat, axes=(1, 2, 3)))
        omega = np.real(np.fft.ifftn(omega_hat, axes=(1, 2, 3)))

        times.append(t)
        mean = vel.mean(axis=(1, 2, 3))
        mean_velocities.append([float(v) for v in mean])
        amplitudes.append(float(np.sqrt(((vel - mean[:, None, None, None]) ** 2)
                                        .sum(axis=0).mean())))

        if step == steps:
            break

        non_linear = np.stack([
            omega[1] * vel[2] - omega[2] * vel[1],
            omega[2] * vel[0] - omega[0] * vel[2],
            omega[0] * vel[1] - omega[1] * vel[0],
        ], axis=0)
        non_linear_hat = np.fft.fftn(non_linear, axes=(1, 2, 3))
        if dealias:
            non_linear_hat = np.where(mask, non_linear_hat, 0.0)
        # d(omega)/dt = -curl(omega x u) + nu laplacian(omega): the vorticity
        # equation carries a *curl* of the cross product, not the cross product
        # itself (the cross product belongs to the velocity equation).
        curl_hat = np.empty_like(non_linear_hat)
        curl_hat[0] = 1j * (ky[0] * non_linear_hat[2] - kz[0] * non_linear_hat[1])
        curl_hat[1] = 1j * (kz[0] * non_linear_hat[0] - kx[0] * non_linear_hat[2])
        curl_hat[2] = 1j * (kx[0] * non_linear_hat[1] - ky[0] * non_linear_hat[0])
        # IMEX: explicit non-linear term, exponential (implicit) viscous term.
        omega_hat = (omega_hat - dt * curl_hat) / (1.0 + dt * nu * k2)

    return {"times": times, "amplitudes": amplitudes,
            "mean_velocity": mean_velocities}


def fit_decay_rate(times, amplitudes) -> float:
    """Least-squares slope of ``ln a`` against ``t`` (the ``t = 0`` sample is
    dropped, as everywhere else in this repository)."""
    t = np.asarray(times[1:], dtype=float)
    a = np.abs(np.asarray(amplitudes[1:], dtype=float))
    keep = a > 0.0
    t, a = t[keep], a[keep]
    tc = t - t.mean()
    return float(-(tc * (np.log(a) - np.log(a).mean())).sum() / (tc * tc).sum())


# --------------------------------------------------------------------------- #
# initial conditions
# --------------------------------------------------------------------------- #
def taylor_green_vorticity(n: int) -> np.ndarray:
    """Analytic vorticity of the 3-D Taylor-Green vortex on an ``n^3`` grid.

    u = (sin x cos y cos z, -cos x sin y cos z, 0)
    omega = curl(u) = (-cos x sin y sin z, -sin x cos y sin z, 2 sin x sin y cos z)
    """
    axis = np.arange(n) * (TWO_PI / n)
    x = axis[:, None, None]
    y = axis[None, :, None]
    z = axis[None, None, :]
    wx = -np.cos(x) * np.sin(y) * np.sin(z)
    wy = -np.sin(x) * np.cos(y) * np.sin(z)
    wz = 2.0 * np.sin(x) * np.sin(y) * np.cos(z)
    return np.stack(np.broadcast_arrays(wx, wy, wz), axis=0).copy()


def double_shear_vorticity(n: int) -> np.ndarray:
    """Vorticity of ``u_x = sin y sin z`` (the convective term vanishes)."""
    axis = np.arange(n) * (TWO_PI / n)
    x = axis[:, None, None]
    y = axis[None, :, None]
    z = axis[None, None, :]
    wx = np.zeros_like(x + y + z)
    wy = np.sin(y) * np.cos(z) * np.ones_like(x)
    wz = -np.cos(y) * np.sin(z) * np.ones_like(x)
    return np.stack(np.broadcast_arrays(wx, wy, wz), axis=0).copy()


def taylor_green_2d_vorticity(n: int) -> np.ndarray:
    """Vorticity of the z-invariant 2-D Taylor-Green field.

    u = (sin x cos y, -cos x sin y, 0);  omega = (0, 0, 2 sin x sin y)
    (the convective term of this field is a pure gradient, so the decay rate is
    exactly ``2 nu`` -- the code check for the non-linear branch).
    """
    axis = np.arange(n) * (TWO_PI / n)
    x = axis[:, None, None]
    y = axis[None, :, None]
    z = axis[None, None, :]
    wz = 2.0 * np.sin(x) * np.sin(y) * np.ones_like(z * 1.0)
    wx = np.zeros_like(wz)
    wy = np.zeros_like(wz)
    return np.stack([wx, wy, wz], axis=0).copy()


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64,
                        help="grid points per direction")
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--t-end", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-checks", action="store_true")
    args = parser.parse_args(argv)

    out: dict = {
        "method": "pseudo-spectral vorticity-stream function, 2/3 dealiasing, "
                  "IMEX time step (explicit non-linear, exponential viscous)",
        "grid": args.n,
        "nu": args.nu,
        "t_end": args.t_end,
        "dt": args.dt,
        "domain": "triply periodic cube, side 2*pi",
        "independent_of": "tensorsph (this file imports numpy only)",
    }

    if not args.skip_checks:
        checks = {}
        # (1) linear field: the convective term vanishes identically.
        t0 = time.time()
        run = spectral_run(double_shear_vorticity(args.n), args.nu, args.t_end,
                           args.dt)
        rate = fit_decay_rate(run["times"], run["amplitudes"])
        checks["linear_check"] = {
            "field": "u_x = sin(y) sin(z) (convective term vanishes)",
            "exact_rate": 2.0 * args.nu,
            "measured_rate": rate,
            "rel_error": (rate - 2.0 * args.nu) / (2.0 * args.nu),
            "wall_clock_s": time.time() - t0,
        }
        # (2) 2-D Taylor-Green: the convective term is a pure gradient, so the
        #     decay is still exactly ``2 nu``; this exercises the non-linear
        #     branch of the code.
        t0 = time.time()
        run = spectral_run(taylor_green_2d_vorticity(args.n), args.nu, args.t_end,
                           args.dt)
        rate = fit_decay_rate(run["times"], run["amplitudes"])
        checks["tg2d_check"] = {
            "field": "u = (sin x cos y, -cos x sin y, 0) (z-invariant 2-D TG)",
            "exact_rate": 2.0 * args.nu,
            "measured_rate": rate,
            "rel_error": (rate - 2.0 * args.nu) / (2.0 * args.nu),
            "wall_clock_s": time.time() - t0,
        }
        out["self_checks"] = checks

    t0 = time.time()
    run = spectral_run(taylor_green_vorticity(args.n), args.nu, args.t_end,
                       args.dt)
    rate = fit_decay_rate(run["times"], run["amplitudes"])
    linear_rate = 3.0 * args.nu
    out["case"] = {
        "field": "u0 = (sin x cos y cos z, -cos x sin y cos z, 0)",
        "amplitude_measure": "sqrt(<|u - <u>|^2>)",
        "linearised_rate": linear_rate,
        "measured_rate_ns": rate,
        "nonlinearity_correction_rel": (rate - linear_rate) / linear_rate,
        "amplitude0": run["amplitudes"][0],
        "amplitude_final": run["amplitudes"][-1],
        "amplitude_ratio_final_over_initial": (run["amplitudes"][-1]
                                               / run["amplitudes"][0]),
        "exact_linearised_ratio_at_t_end": math.exp(-linear_rate * args.t_end),
        "mean_velocity_final": run["mean_velocity"][-1],
        "wall_clock_s": time.time() - t0,
    }
    out["series"] = {"times": run["times"], "amplitudes": run["amplitudes"]}

    text = json.dumps(out, indent=2) + "\n"
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print("wrote %s" % path)
    print(json.dumps({k: v for k, v in out.items() if k != "series"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
