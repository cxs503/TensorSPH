"""2-D periodic SPH for the linear acoustic wave (SPH-ACOUSTIC-WAVE-2D).

Uses numpy-compatible quintic kernel implementation.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

__all__ = [
    "Wave2DConfig",
    "run_acoustic_wave_2d",
    "measure_wave_speed",
    "tait_pressure",
    "linear_sound_speed",
]


@dataclass
class Wave2DConfig:
    """Configuration of the 2-D periodic acoustic-wave SPH (SI units)."""

    #: number of particles per side = lambda / dx (resolution)
    n_particles_x: int = 40
    n_particles_y: int = 40
    #: box size = one wavelength [m]
    L: float = 1.0
    #: reference density [kg/m^3]
    rho0: float = 1000.0
    #: EOS sound speed [m/s]
    c0: float = 20.0
    #: Tait exponent (water-like)
    gamma: float = 7.0
    #: Mach number of the perturbation (small-amplitude limit)
    Ma: float = 5e-4
    #: end time = 2 acoustic periods [s]
    t_end: float = 0.1
    #: smoothing length in units of the lattice spacing
    h_factor: float = 1.3
    #: CFL number for the acoustic step
    cfl: float = 0.2
    #: Monaghan artificial viscosity (0 = off; the linear wave is non-dissipative)
    alpha_av: float = 0.0
    beta_av: float = 0.0
    #: number of output snapshots (including t = 0)
    n_out: int = 41
    #: random seed (determinism; the lattice is regular so this is a no-op)
    seed: int = 0

    @property
    def dx(self) -> float:
        return self.L / self.n_particles_x

    @property
    def dy(self) -> float:
        return self.L / self.n_particles_y

    @property
    def h(self) -> float:
        return self.h_factor * self.dx

    @property
    def k(self) -> float:
        return 2.0 * math.pi / self.L

    @property
    def omega(self) -> float:
        return self.c0 * self.k

    @property
    def period(self) -> float:
        return self.L / self.c0

    @property
    def bulk_modulus(self) -> float:
        return self.rho0 * self.c0**2 / self.gamma

    @property
    def support(self) -> float:
        return 3.0 * self.h  # quintic support

    @property
    def velocity_amplitude(self) -> float:
        return self.c0 * self.Ma

    @property
    def density_amplitude(self) -> float:
        return self.rho0 * self.Ma

    @property
    def pressure_amplitude(self) -> float:
        return self.rho0 * self.c0**2 * self.Ma

    def validate(self) -> None:
        if self.n_particles_x < 8 or self.n_particles_y < 8:
            raise ValueError("n_particles_x and n_particles_y must be >= 8")
        if self.L <= 0 or self.rho0 <= 0 or self.c0 <= 0 or self.gamma <= 0:
            raise ValueError("L, rho0, c0 and gamma must be positive")
        if not 0 < self.Ma < 0.05:
            raise ValueError("Ma must be in the small-amplitude limit (0, 0.05)")
        if self.t_end <= 0:
            raise ValueError("t_end must be positive")
        if self.h_factor <= 0 or not 0 < self.cfl <= 0.5:
            raise ValueError("h_factor > 0 and cfl in (0, 0.5] required")


def tait_pressure(rho: np.ndarray, cfg: Wave2DConfig) -> np.ndarray:
    """Tait EOS ``p = B[(rho/rho0)^gamma - 1]`` (barotropic, no cut-off)."""
    B = cfg.bulk_modulus
    return B * ((rho / cfg.rho0) ** cfg.gamma - 1.0)


def linear_sound_speed(cfg: Wave2DConfig) -> float:
    """``c0 = sqrt(dp/drho)|_rho0`` for the Tait EOS (closed form)."""
    return cfg.c0


def _quintic_shape_numpy(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dimensionless quintic spline ``f(q)`` and ``f'(q)`` (piecewise, numpy version)."""
    q = np.clip(q, 0.0, None)
    one_minus = np.clip(1.0 - q, 0.0, None)
    two_minus = np.clip(2.0 - q, 0.0, None)
    three_minus = np.clip(3.0 - q, 0.0, None)

    f = three_minus**5
    df = -5.0 * three_minus**4
    inner2 = q < 2.0
    f = np.where(inner2, f - 6.0 * two_minus**5, f)
    df = np.where(inner2, df + 30.0 * two_minus**4, df)
    inner1 = q < 1.0
    f = np.where(inner1, f + 15.0 * one_minus**5, f)
    df = np.where(inner1, df - 75.0 * one_minus**4, df)
    outside = q >= 3.0
    f = np.where(outside, np.zeros_like(f), f)
    df = np.where(outside, np.zeros_like(df), df)
    return f, df


def _quintic_kernel_gradient_vectorized(dx: np.ndarray, dy: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """2-D quintic kernel gradient for all pairs.
    
    Parameters
    ----------
    dx, dy : (N, N) arrays of pair separations
    h : smoothing length
    
    Returns
    -------
    grad_x, grad_y : (N, N) arrays of gradient components
    """
    r = np.sqrt(dx**2 + dy**2)
    q = r / h
    
    # Use the numpy-compatible quintic shape function
    f, df = _quintic_shape_numpy(q)
    
    # dW/dr = alpha / h^(d+1) * f'(q)
    alpha = 7.0 / (478.0 * math.pi)
    dwdr = alpha / h**3 * df
    
    # grad = dW/dr * delta / r
    inv_r = np.where(r > 1e-300, 1.0 / r, 0.0)
    grad_x = dwdr * inv_r * dx
    grad_y = dwdr * inv_r * dy
    
    return grad_x, grad_y


def _forces_vectorized(x: np.ndarray, y: np.ndarray, rho: np.ndarray, v_x: np.ndarray, v_y: np.ndarray,
                       cfg: Wave2DConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Acceleration and density rate for the 2-D periodic SPH state (vectorized).

    Returns ``(ax, ay, drho)`` with
        a_i    = -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW_ij
        drho_i =  sum_j m_j (v_i - v_j) dot gradW_ij
    """
    N = cfg.n_particles_x * cfg.n_particles_y
    L = cfg.L
    h = cfg.h
    m = cfg.rho0 * cfg.dx * cfg.dy  # uniform particle mass

    # Pair geometry
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    
    # wrap to [-L/2, L/2)
    dx = dx - L * np.round(dx / L)
    dy = dy - L * np.round(dy / L)
    
    # Kernel gradient
    grad_x, grad_y = _quintic_kernel_gradient_vectorized(dx, dy, h)
    
    # Mask for neighbors within support
    r = np.sqrt(dx**2 + dy**2)
    mask = (r < 3.0 * h) & (r > 1e-15)
    
    # Pressure
    p = tait_pressure(rho, cfg)
    rho_safe = np.maximum(rho, 1e-6)
    
    # symmetric pressure form (pair-antisymmetric -> momentum conserved)
    pi_term = p[:, None] / rho_safe[:, None] ** 2 + p[None, :] / rho_safe[None, :] ** 2
    
    # Accumulate forces (vectorized)
    ax = -np.sum(m * pi_term * grad_x, axis=1)
    ay = -np.sum(m * pi_term * grad_y, axis=1)
    
    # continuity
    dvx = v_x[:, None] - v_x[None, :]
    dvy = v_y[:, None] - v_y[None, :]
    drho = np.sum(m * (dvx * grad_x + dvy * grad_y), axis=1)
    
    return ax, ay, drho


def run_acoustic_wave_2d(cfg: Wave2DConfig,
                   output_times: Optional[List[float]] = None) -> dict:
    """Run the 2-D periodic acoustic-wave SPH.

    Returns a dict with ``snapshots`` (list of ``{"t", "x", "y", "rho", "v", "p"}``),
    ``config`` and ``diagnostics`` (steps, dt, mean-density / mean-velocity
    drift -- the wave is a zero-mean perturbation, so any secular drift of the
    mean is a numerical artifact).
    """
    cfg.validate()
    Nx = cfg.n_particles_x
    Ny = cfg.n_particles_y
    L = cfg.L
    k = cfg.k

    # regular periodic lattice
    x = np.arange(Nx, dtype=np.float64) * cfg.dx
    y = np.arange(Ny, dtype=np.float64) * cfg.dy
    X, Y = np.meshgrid(x, y, indexing='ij')
    x_flat = X.flatten()
    y_flat = Y.flatten()
    
    N = Nx * Ny
    
    # small-amplitude right-going wave (drho/rho0 = v/c0 = Ma)
    rho = cfg.rho0 + cfg.density_amplitude * np.cos(k * x_flat)
    v_x = cfg.velocity_amplitude * np.cos(k * x_flat)
    v_y = np.zeros(N)

    if output_times is None:
        output_times = np.linspace(0.0, cfg.t_end, cfg.n_out).tolist()
    output_times = sorted(float(t) for t in output_times)

    t = 0.0
    step = 0
    max_steps = 200000
    snapshots = []
    out_idx = 0

    # record t = 0
    snapshots.append({
        "t": 0.0, "x": x_flat.copy(), "y": y_flat.copy(),
        "rho": rho.copy(), "v": np.stack([v_x, v_y], axis=-1).copy(),
        "p": tait_pressure(rho, cfg).copy(),
    })
    out_idx = 1

    while t < cfg.t_end - 1e-14 and step < max_steps:
        # acoustic CFL step
        max_signal = cfg.c0 + float(np.max(np.sqrt(v_x**2 + v_y**2)))
        dt = cfg.cfl * cfg.h / (max_signal + 1e-12)
        dt = min(dt, cfg.t_end - t)
        if dt < 1e-14:
            break

        # ---- RK2 (midpoint): two force evaluations per step ----
        ax0, ay0, drho0 = _forces_vectorized(x_flat, y_flat, rho, v_x, v_y, cfg)

        # half-step state
        x_h = x_flat + 0.5 * dt * v_x
        y_h = y_flat + 0.5 * dt * v_y
        rho_h = rho + 0.5 * dt * drho0
        v_x_h = v_x + 0.5 * dt * ax0
        v_y_h = v_y + 0.5 * dt * ay0
        # wrap positions back onto the torus
        x_h = x_h - L * np.floor(x_h / L)
        y_h = y_h - L * np.floor(y_h / L)

        ax1, ay1, drho1 = _forces_vectorized(x_h, y_h, rho_h, v_x_h, v_y_h, cfg)

        # full step
        x_flat = x_flat + dt * v_x_h
        y_flat = y_flat + dt * v_y_h
        rho = rho + dt * drho1
        v_x = v_x + dt * ax1
        v_y = v_y + dt * ay1
        x_flat = x_flat - L * np.floor(x_flat / L)
        y_flat = y_flat - L * np.floor(y_flat / L)

        t += dt
        step += 1

        # record snapshots at the requested times
        while out_idx < len(output_times) and t >= output_times[out_idx] - 1e-14:
            snapshots.append({
                "t": output_times[out_idx], "x": x_flat.copy(), "y": y_flat.copy(),
                "rho": rho.copy(), "v": np.stack([v_x, v_y], axis=-1).copy(),
                "p": tait_pressure(rho, cfg).copy(),
            })
            out_idx += 1

    # diagnostics: the wave is a zero-mean perturbation, so the meaningful
    # conservation checks are the secular drift of the mean density / velocity
    # and the preservation of the Fourier amplitude (no numerical damping).
    rho_mean_drift = float(np.mean(rho) - cfg.rho0) / cfg.rho0
    v_mean_drift = float(np.sqrt(np.mean(v_x**2 + v_y**2))) / cfg.c0

    return {
        "config": asdict(cfg),
        "snapshots": snapshots,
        "diagnostics": {
            "steps": step,
            "dt": dt,
            "density_mean_drift_rel": rho_mean_drift,
            "velocity_mean_drift_rel": v_mean_drift,
            "max_velocity": float(np.max(np.sqrt(v_x**2 + v_y**2))),
        },
    }


def measure_wave_speed(snapshots: List[dict], cfg: Wave2DConfig) -> dict:
    """Wave speed from the phase of the spatial Fourier mode of ``rho - rho0``.

    ``P_k(t) = sum_i (rho_i - rho0) exp(-i k x_i)``; for a right-going wave the
    phase is ``-omega t``, so ``c_measured = -dphi/dt / k`` (linear fit over the
    unwrapped phase).  Returns ``c_measured``, ``omega_measured``, the phase
    fit residual and the per-snapshot Fourier amplitude.
    """
    k = cfg.k
    N = cfg.n_particles_x * cfg.n_particles_y
    L = cfg.L
    
    # Use the correct x coordinates from the first snapshot
    x = snapshots[0]["x"]
    
    # Precompute the Fourier mode
    exp_ikx = np.exp(-1j * k * x)
    
    phases = []
    amplitudes = []
    times = []
    
    for snap in snapshots:
        t = snap["t"]
        rho = snap["rho"]
        drho = rho - cfg.rho0
        
        # P_k(t)
        P_k = np.sum(drho * exp_ikx)
        
        phases.append(np.angle(P_k))
        amplitudes.append(np.abs(P_k))
        times.append(t)
        
    phases = np.array(phases)
    times = np.array(times)
    amplitudes = np.array(amplitudes)
    
    # Unwrap phases
    phases_unwrapped = np.unwrap(phases)
    
    # Linear fit: phi = -omega t + phi0
    # omega_measured = -slope
    slope, intercept = np.polyfit(times, phases_unwrapped, 1)
    omega_measured = -slope
    c_measured = omega_measured / k
    
    # Residual
    phi_fit = slope * times + intercept
    residual = np.sqrt(np.mean((phases_unwrapped - phi_fit)**2))
    
    # Amplitude decay (numerical damping)
    if amplitudes[0] > 0:
        amplitude_decay = 1.0 - amplitudes[-1] / amplitudes[0]
    else:
        amplitude_decay = 0.0
        
    return {
        "c_measured": float(c_measured),
        "omega_measured": float(omega_measured),
        "phase_residual": float(residual),
        "amplitude_decay": float(amplitude_decay),
        "per_snapshot": {
            "t": times.tolist(),
            "phase": phases_unwrapped.tolist(),
            "amplitude": amplitudes.tolist(),
        }
    }


if __name__ == "__main__":
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="2D Acoustic Wave Benchmark")
    parser.add_argument("--c0", type=float, default=20.0, help="EOS sound speed [m/s]")
    parser.add_argument("--lambda", type=float, default=1.0, dest="wavelength", help="Wavelength [m]")
    parser.add_argument("--amplitude", type=float, default=0.01, help="Velocity amplitude [m/s]")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[40, 80], help="Resolutions (particles per side)")
    parser.add_argument("--t-end", type=float, default=0.1, help="End time [s]")
    parser.add_argument("--output", type=str, default="results.json", help="Output file")
    args = parser.parse_args()
    
    results = {}
    
    for res in args.resolutions:
        print(f"Running resolution {res}x{res}...")
        cfg = Wave2DConfig(
            n_particles_x=res,
            n_particles_y=res,
            L=args.wavelength,
            rho0=1000.0,
            c0=args.c0,
            gamma=7.0,
            Ma=args.amplitude / args.c0,
            t_end=args.t_end,
            h_factor=1.3,
            cfl=0.2,
            n_out=41,
        )
        
        output = run_acoustic_wave_2d(cfg)
        meas = measure_wave_speed(output["snapshots"], cfg)
        
        results[f"res_{res}"] = {
            "config": output["config"],
            "diagnostics": output["diagnostics"],
            "measurement": meas,
        }
        print(f"  c_measured = {meas['c_measured']:.6f} m/s (ref = {args.c0} m/s, rel_err = {(meas['c_measured'] - args.c0)/args.c0*100:.4f}%)")
        
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"Results written to {args.output}")
