"""Small, transparent 2-D WCSPH droplet-impact prototype (PyTorch).

Physical scope: weakly-compressible SPH with density summation, a Tait equation
of state, a symmetric pressure-force form, regularized laminar viscosity,
gravity, and static wall particles. Execution success is not evidence of
physical accuracy; see ``docs/benchmarks/`` for what has and has not been
verified.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import platform
import subprocess
import warnings

import torch

from .density_diffusion import (
    FORMS as DENSITY_DIFFUSION_FORMS,
    molteni_colagrossi_rate,
    rate_from_positions,
)
from .compression_regularization import (
    NORMALIZATIONS as COMPRESSION_NORMALIZATIONS,
    RULES as COMPRESSION_RULES,
    CompressionRegularization,
    average_inverse_reference_compression,
    compression_summation,
    regularize as regularize_compression,
)
from .neighbor_search import PairListCache, cell_linked_pairs
from .transport_velocity import transport_velocity_correction


__version__ = "0.8.0"

# The Morris et al. (1997) discrete Laplacian carries a factor 2:
#   laplacian(v)_i ~= 2 sum_j (m_j / rho_j) (v_i - v_j) . (-r_ij . grad_i W) / (r^2 + eta^2)
# Without it the operator applies exactly half the requested kinematic
# viscosity. That was measured on a smooth sinusoidal field at dx = 0.04, 0.02,
# 0.01 and h/dx = 1.1..1.7: the ratio of applied to analytic Laplacian was
# 0.500 to three decimals in every case, i.e. a normalization constant rather
# than a discretization error. test_viscosity_is_calibrated pins this.
VISCOUS_LAPLACIAN_FACTOR = 2.0


class SimulationUnstableError(FloatingPointError):
    """Raised when a run violates one of its numerical acceptance criteria."""


@dataclass
class Config:
    """Case configuration.

    ``dt`` defaults to a value that satisfies the acoustic Courant limit
    ``dt * c0 / h <= max_courant`` with roughly 20% of margin. ``run`` rejects
    configurations that exceed the limit instead of silently producing an
    unstable run.

    ``hydrostatic_init`` assigns particle masses from the analytical hydrostatic
    density profile instead of a uniform ``rho0 dx^2``. It makes the initial
    state a discrete equilibrium (the pressure gradient cancels gravity) at the
    cost of a slightly larger total mass, because a resting column is compressed.
    It is off by default: measured on B1 it does not tighten the time-averaged
    hydrostatic profile, only the first instant. See
    docs/benchmarks/hydrostatic.md.

    ``wall_friction`` blends the wall's tangential condition: 0 gives free slip
    (viscosity acts between fluid particles only) and 1 gives a no-slip wall
    (viscosity also acts between fluid and wall particles, whose velocity is
    zero). It does nothing without wall particles.

    ``pair_skin_factor`` scales the Verlet skin used to reuse neighbour lists:
    the skin is ``pair_skin_factor * h``, and the list is rebuilt once any
    particle has moved half a skin. Set it to zero to rebuild pairs every step.
    Reuse does not change the result, only the cost: the default 0.25 was chosen
    by measurement on the impact case (see docs/benchmarks/neighbor-search.md).

    ``density_calibration`` builds the lattice mass as ``rho0 / sum_j W`` instead
    of ``rho0 dx^2``. The discrete kernel sum is not its integral, so the plain
    lattice mass starts the interior at ``rho/rho0 = 1 + b`` with ``b = 5.88e-3``
    at ``h = 1.3 dx``; the Tait law converts that offset into a startup pressure
    of 2.4 kPa at ``c0 = 20 m/s``, independent of the case being solved. The
    calibrated mass makes the interior start at exactly ``rho0`` so the
    background pressure is zero to machine precision. Both fluid and wall
    particles use it. See docs/verification_lattice_mass_calibration.md for the
    measurements and the (small) cost on the impact transient.

    ``density_diffusion`` is the coefficient ``delta`` of the diffusive term of
    Antuono, Colagrossi & Marrone (2012). Zero disables it, which is the
    default. It is *not* delta-SPH proper: delta-SPH integrates the continuity
    equation, while this solver obtains density by summation every step, so the
    term here acts as a rate applied to the summation density over ``dt``. The
    scheme, its invariants and what it measured on B1/B2 are documented in
    docs/benchmarks/free-surface-treatment.md.
    """

    dx: float = 0.025
    h_factor: float = 1.3
    rho0: float = 1000.0
    sound_speed: float = 20.0
    gamma: float = 7.0
    gravity: float = 9.81
    viscosity: float = 0.01
    dt: float = 4.0e-4
    steps: int = 750
    output_every: int = 50
    pool_width: float = 1.0
    pool_depth: float = 0.35
    drop_radius: float = 0.10
    drop_center_y: float = 0.49
    device: str = "auto"
    boundary: str = "wall"
    wall_layers: int = 3
    max_courant: float = 0.3
    max_density_error: float = 0.05
    max_mach: float = 0.10
    fail_fast: bool = True
    pair_skin_factor: float = 0.25
    hydrostatic_init: bool = False
    # Divide the lattice kernel-sum bias out of the initial particle mass
    # (tensorsph.initial_density). Off by default so every published number
    # stays reproducible; on, the sum-density of every complete-support particle
    # is rho0 to machine precision instead of rho0 (1 + 5.9e-3). That bias is a
    # *uniform spurious pressure* B[(1+b)^gamma - 1] = 2.4 kPa at c0 = 20 m/s,
    # 6.7x the 360 Pa Young-Laplace signal of a 2 cm water drop
    # (docs/verification_initial_density_calibration.md).
    calibrate_initial_mass: bool = False
    wall_friction: float = 0.0
    density_diffusion: float = 0.0
    # Form of the diffusive density term (:mod:`tensorsph.density_diffusion`).
    # ``"molteni"`` is the shipped Molteni & Colagrossi term; ``"antuono"``
    # adds the local density-gradient correction, which makes the term vanish
    # identically on a hydrostatic (linear-density) field even where the
    # kernel support is truncated by a free surface or a wall -- the
    # resting-flume spurious-current defect F1 of
    # benchmarks/startup_quiescence. See docs/verification_density_diffusion.md.
    density_diffusion_form: str = "molteni"
    # Eigenvalue floor (in units of trace(M)/D) of the renormalisation matrix
    # used by the corrected form, so an almost missing support direction is
    # left uncorrected instead of being amplified.
    density_diffusion_eigenvalue_floor: float = 0.1
    density_calibration: bool = True
    # Adaptive time step. Off by default: a fixed step keeps every published
    # number reproducible bit for bit. When on, ``dt`` starts at the configured
    # value, shrinks to whatever the current maximum speed allows, and grows back
    # by at most ``dt_growth`` per step. The configured ``dt`` is always the cap.
    adaptive_dt: bool = False
    dt_growth: float = 1.1
    # Headroom on the adaptive step. The limits are evaluated with the speed at
    # the *start* of the step, and a particle can accelerate during it, so a step
    # sitting exactly on the limit can be exceeded by the time it is taken. A
    # 200 m/s^2 gravity case measured 0.979 against a 0.9 limit without this.
    dt_safety: float = 0.9
    # Surface tension coefficient (N/m). Zero disables surface tension (default,
    # backward compatible). When > 0, activates the Continuum Surface Force (CSF)
    # model of Brackbill et al. (1992).
    surface_tension_coefficient: float = 0.0
    # Contact angle at walls (radians). None disables contact angle BC.
    # theta < pi/2: hydrophilic (wetting), theta > pi/2: hydrophobic.
    contact_angle: float | None = None
    # Thickness of the contact-angle blend, in units of h
    # (tensorsph.csf_consistent.apply_contact_angle_boundary). 2.0 = the
    # Brackbill wall-adhesion stencil (one kernel support). Exposed so the
    # thickness can be studied without monkey-patching, see
    # benchmarks/contact_angle/diagnose_bc.py --study reach.
    contact_angle_reach: float = 2.0
    # Contact-angle *force* model. "rotate" = the shipped interface-normal BC
    # (tensorsph.csf_consistent.apply_contact_angle_boundary), which rotates the
    # near-wall CSF force direction and therefore applies no per-unit-length
    # traction -- measured response slope -0.025 over theta_set 60..120 deg
    # (docs/verification_contact_angle_bc.md). "young" = explicit wall-adhesion
    # traction sigma cos(theta) along the wall (tensorsph.contact_angle_isph,
    # calibrated on analytic contact-line geometry); "brackbill" = the
    # sigma (n_wall - cos theta n) amplitude form of the same literature, kept as
    # the audited alternative.
    contact_angle_model: str = "rotate"
    # CSF surface-tension discretisation. "consistent" = kernel-sum colour with
    # first-order (MLS) consistent operators (tensorsph.csf_consistent), the
    # scheme verified against the Young-Laplace law; "legacy" = the original
    # neighbour-count colour with uncorrected operators, kept for A/B.
    csf_scheme: str = "consistent"
    # CSF curvature operator inside the "consistent" scheme.
    # "fit_quadratic" (default) = weighted local quadratic interface fit,
    #   curvature error < 1 % on a circle (docs/verification_surface_tension_curvature.md);
    # "mls" = div n with MLS-consistent operators, +25 % on a circle, kept for A/B;
    # "fit_circle" = algebraic circle fit, unstable on lattice data.
    #: Normalisation of the CSF surface delta function: ``"legacy"`` = 2*|grad c|
    #: (the m2188 single-phase special case, which leaves the integrated force
    #: 20-35 % low), ``"local_range"`` = |grad c| / (c_bulk - c_void) measured on
    #: each particle's own support.  See
    #: docs/verification_effective_sigma_delta_normalization.md.
    csf_delta_normalization: str = "legacy"
    csf_curvature: str = "fit_quadratic"
    # Free-surface pressure closure. Density summation under-counts neighbours at
    # a free surface, so an outer-shell particle has rho < rho0 and the Tait law
    # (which clamps at p = 0) gives it zero pressure whatever the interior
    # pressure is. The pressure then cannot follow the analytic profile across
    # the interface and the interior relaxes to a fraction of the Laplace value
    # (measured: -34 % to -38 %, docs/verification_laplace_pressure_floor.md).
    # When on, a particle with rho < surface_pressure_threshold * rho0 gets the
    # kernel-weighted extrapolation of its neighbours' pressures instead:
    #     p_i = max(0, sum_j (p_j + rho_j g.r_ji) W_ij / sum_j W_ij)
    # (Adami, Ihmsen & Adams 2012, J. Comput. Phys. 231:7057, section 3.3). Off
    # by default so every published number stays reproducible.
    surface_pressure_closure: bool = False
    surface_pressure_threshold: float = 0.99
    # "interior": only already-known particles donate (a one-sided extrapolation
    # from the bulk, applied in surface_pressure_layers passes); "all": the
    # literal Adami formula, in which the free-surface neighbours' p = 0 also
    # takes part, and one pass suffices.
    surface_pressure_donors: str = "interior"
    surface_pressure_layers: int = 2
    # Shepard (kernel-normalized) summation density:
    #     rho_i <- rho_i * S_full / sum_j W_ij,
    # with S_full the discrete kernel sum over a complete lattice
    # (lattice_kernel_sum). A particle at the free surface loses support: one row
    # below it the discrete sum is already 2.4 % short and the row at the surface
    # is 24 % short (measured at h = 1.3 dx), which the Tait law turns into p = 0
    # over a band two to three rows deep -- a still wave flume is then noisy at
    # the surface and a hydrostatic column does not hold itself up. Off by
    # default so every published number stays reproducible.
    density_renormalization: bool = False
    # Boundary-consistent summation density: the static wall particles enter the
    # fluid's density summation with the density their own extrapolated pressure
    # implies (Adami et al. 2012 eq. 11 -> Tait inverse) instead of the nominal
    # rho0, and the wall-face pressure is then re-extrapolated from the corrected
    # field. With a stiff Tait law the nominal rho0 walls put a density step at
    # the interface that the EOS amplifies by ~100x: a hydrostatic column at
    # c0 = 20 m/s, gamma = 7 supported only 73.4 % of its weight at its floor and
    # that deficit sat in the two wall-adjacent rows, whose pressure gradient was
    # *inverted* (docs/force_from_fluid/README.md). Enabling this closes both the
    # floor reaction and the gate thrust to a few percent of the closed-form
    # hydrostatic loads. Off by default so every published number stays
    # reproducible; requires density_regularization='none' (see the check in
    # ``rhs``).
    boundary_consistent_density: bool = False
    # Compression-based density regularization -- a port of SPHinXsys
    # (:mod:`tensorsph.compression_regularization`, cross-checked in
    # docs/xval_sphinxsys_compression_density_regularization.md). "none" keeps
    # the summation density above; "compression" *replaces* it every step by
    #     rho_i = rule(K_i) * rho0,   K_i = W(0) Vref_i + (1/Kref) sum_j W_ij Vref_j,
    # with Vref = m / rho0 the reference volume, Kref the global inverse
    # reference compression (AverageCompression) and rule in {"internal",
    # "free_surface", "free_stream"}. It is an alternative to the summation
    # density, not a term on top of it, so it cannot be combined with
    # density_renormalization or density_diffusion (both raise).
    density_regularization: str = "none"
    compression_regularization_rule: str = "free_surface"
    # "reference_mean" = SPHinXsys master (neighbour sum scaled by 1/Kref);
    # "none" = the formulation before commit 375ec50b42 (2026-07-19).
    compression_normalization: str = "reference_mean"
    # Velocity-form particle shifting (Lind et al. 2012), *not* the SPHinXsys
    # transport-velocity correction: "on" applies δv = -A·∇C/C to the advection
    # velocity, A = C_d·h·v_ref·dt.  The upstream operator (grad-1 inconsistency,
    # position update alpha·h²) lives in tensorsph.transport_velocity_correction
    # and is the one graded by XVAL-SPH-TRANSPORT-VELOCITY-CORRECTION; see
    # tests/test_tvc_attribution.py.
    # See src/tensorsph/transport_velocity.py and docs/verification_transport_velocity.md.
    transport_velocity: str = "off"
    transport_velocity_strength: float = 1.0
    # Reference speed for the transport-velocity coefficient. When None, uses
    # the sound speed (c0); otherwise the given value. A resting column needs
    # a non-zero floor to relax the lattice.
    transport_velocity_v_ref: float | None = None


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #

def cubic_spline_kernel(r: torch.Tensor, h: float) -> torch.Tensor:
    """2-D cubic spline kernel W(r,h), normalized by 10/(7*pi*h**2).

    Valid for two spatial dimensions only: the normalisation ``10/(7 pi h^2)``
    is the 2-D one. ``rhs`` and ``run`` reject other dimensions instead of
    silently applying this normalisation to a 3-D cloud.
    """
    q = r / h
    sigma = 10.0 / (7.0 * math.pi * h * h)
    first = 1.0 - 1.5 * q.square() + 0.75 * q.pow(3)
    second = 0.25 * (2.0 - q).clamp_min(0).pow(3)
    shape = torch.where(q < 1.0, first, torch.where(q < 2.0, second, 0.0))
    return sigma * shape.clamp_min(0.0)


def cubic_spline_gradient(
    delta: torch.Tensor, h: float, eps: float = 1.0e-12
) -> torch.Tensor:
    """Gradient with respect to x_i for delta_ij = x_i - x_j."""
    r = torch.linalg.vector_norm(delta, dim=-1)
    q = r / h
    sigma = 10.0 / (7.0 * math.pi * h * h)
    dshape = torch.where(
        q < 1.0,
        -3.0 * q + 2.25 * q.square(),
        torch.where(q < 2.0, -0.75 * (2.0 - q).square(), 0.0),
    )
    scale = sigma * dshape / (h * r.clamp_min(eps))
    return delta * scale.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Wendland C2 kernel (Wendland 1995, piecewise-polynomial radial basis, C2)
# --------------------------------------------------------------------------- #
#
# Profile (all dimensions, support 2 h, q = r / h):
#     f(q) = (1 - q/2)^4 (2 q + 1),   0 <= q <= 2
#     f'(q) = -5 q (1 - q/2)^3
# Normalisation is fixed by int W dV = 1:
#     2-D:  sigma = 7 / (4 pi h^2)      (2 pi h^2 int_0^2 f q dq = 1,  int = 2/7)
#     3-D:  sigma = 21 / (16 pi h^3)    (4 pi h^3 int_0^2 f q^2 dq = 1, int = 4/21)
# Both integrals are exact (closed form) and re-verified by quadrature in
# tests/test_kernel_analytic.py -- nothing here is asserted on faith.

def wendland_c2_kernel(r: torch.Tensor, h: float) -> torch.Tensor:
    """2-D Wendland C2 kernel W(r,h), normalised by 7/(4*pi*h**2).

    ``r`` is a non-negative radius (or array of them).  Support is ``2 h``;
    outside it the kernel is exactly zero.
    """
    q = r / h
    sigma = 7.0 / (4.0 * math.pi * h * h)
    t = (1.0 - 0.5 * q).clamp_min(0.0)
    return sigma * t.pow(4) * (2.0 * q + 1.0)


def wendland_c2_gradient(
    delta: torch.Tensor, h: float, eps: float = 1.0e-12
) -> torch.Tensor:
    """Gradient with respect to x_i for delta_ij = x_i - x_j.

    ``grad W = (dW/dr) (delta / r)`` with ``dW/dr = sigma f'(q) / h``; the
    factor ``f'(0) = 0`` removes the ``r = 0`` singularity analytically.
    """
    r = torch.linalg.vector_norm(delta, dim=-1)
    q = r / h
    sigma = 7.0 / (4.0 * math.pi * h * h)
    t = (1.0 - 0.5 * q).clamp_min(0.0)
    dshape = -5.0 * q * t.pow(3)
    scale = sigma * dshape / (h * r.clamp_min(eps))
    return delta * scale.unsqueeze(-1)


def pair_kernels(delta: torch.Tensor, h: float, eps: float = 1.0e-12):
    """Return ``(W, grad W)`` for a batch of pair separations.

    A hot loop needs both the kernel value and its gradient for the same pairs.
    Calling the two public functions separately evaluates the radius, the
    normalised distance ``q`` and the polynomial branch twice. This helper
    shares them and is used by :func:`rhs`; the public functions remain the
    readable single-purpose entry points and are what the tests pin.
    """
    r = torch.linalg.vector_norm(delta, dim=-1)
    q = r / h
    sigma = 10.0 / (7.0 * math.pi * h * h)
    first = 1.0 - 1.5 * q.square() + 0.75 * q.pow(3)
    second = 0.25 * (2.0 - q).clamp_min(0).pow(3)
    shape = torch.where(q < 1.0, first, torch.where(q < 2.0, second, 0.0))
    dshape = torch.where(
        q < 1.0,
        -3.0 * q + 2.25 * q.square(),
        torch.where(q < 2.0, -0.75 * (2.0 - q).square(), 0.0),
    )
    weight = sigma * shape.clamp_min(0.0)
    scale = sigma * dshape / (h * r.clamp_min(eps))
    return weight, delta * scale.unsqueeze(-1)


def density_diffusion_rate(rho: torch.Tensor, mass: torch.Tensor,
                           distance: torch.Tensor, radial: torch.Tensor,
                           neighbours: tuple, cfg: Config) -> torch.Tensor:
    """Rate of the Molteni & Colagrossi diffusive term, on fluid pairs.

    Kept as the public entry point of the shipped form. ``cfg`` selects the
    form: ``"molteni"`` (default) is this function's original arithmetic bit for
    bit, while ``"antuono"`` is rejected here because the hydrostatic correction
    needs the pair displacement vectors and the particle positions -- call
    :func:`tensorsph.density_diffusion.rate_from_positions` (what :func:`rhs`
    does) instead of silently returning the uncorrected term.

    ``rho`` is the summation density, ``radial`` is ``-(delta . grad W)`` per
    pair, and ``neighbours`` are the pair indices. The term is

        D rho_i / Dt = sum_j V_j * 2 (rho_i - rho_j) * (r_i - r_j) . grad W / r^2

    scaled by ``delta * c0 * h``. Written with ``L = -(r . grad W)/r^2 > 0`` it
    is ``-2 delta c0 h sum_j V_j (rho_i - rho_j) L``, which is a diffusion: a
    particle denser than its neighbours loses density.

    The pair contribution is applied as ``-c`` to ``i`` and ``+c V_i/V_j`` to
    ``j``, so ``sum_i V_i drho_i/dt = 0`` exactly: the volume-weighted mean
    density is conserved, and a field that is already uniform is left untouched
    because ``rho_i - rho_j`` vanishes.

    This is the diffusive *term* of delta-SPH, not the delta-SPH scheme: that
    scheme integrates the continuity equation, while this solver obtains
    density by summation, so the rate is applied over one time step.
    """
    if cfg.density_diffusion_form != "molteni":
        raise ValueError(
            "density_diffusion_rate implements the 'molteni' form only; the "
            f"configured form is {cfg.density_diffusion_form!r}. The corrected "
            "form needs the pair displacements and the particle positions: use "
            "tensorsph.density_diffusion.rate_from_positions.")
    scale = 2.0 * cfg.density_diffusion * cfg.sound_speed * cfg.h_factor * cfg.dx
    return molteni_colagrossi_rate(rho, mass, radial, distance.square(),
                                   neighbours, scale)


def tait_pressure(rho: torch.Tensor, cfg: Config,
                  rho0_field: torch.Tensor | None = None) -> torch.Tensor:
    """Tait equation of state, clamped to non-negative pressure.

    Density summation under-counts neighbours at a free surface, so
    ``rho < rho0`` there. The unclamped Tait law would then return a large
    negative (tensile) pressure, which acts as spurious attraction and drives
    the well-known tensile instability. Clamping at zero pressure is the
    standard first-order free-surface treatment for WCSPH; it is not a
    surface-tension model.

    ``rho0_field`` optionally supplies a *per-particle* reference density
    (two-fluid WCSPH, e.g. a lock-exchange gravity current): each particle is
    then measured against its own rest density, so a light fluid whose rest
    density is below ``cfg.rho0`` is no longer clamped to zero pressure by the
    heavy fluid's reference. With ``rho0_field=None`` the scalar ``cfg.rho0``
    is used and the result is bit-identical to the historical behaviour.
    """
    if rho0_field is None:
        rho0 = cfg.rho0
    else:
        rho0 = rho0_field
    bulk = rho0 * cfg.sound_speed**2 / cfg.gamma
    ratio = (rho / rho0).clamp_min(0.01)
    return (bulk * (ratio.pow(cfg.gamma) - 1.0)).clamp_min(0.0)

def free_surface_pressure(pos, rho, pressure, delta, wij, i, j, cfg) -> torch.Tensor:
    """Extrapolate pressure onto the free surface (Adami et al. 2012, section 3.3).

    ``delta = x_i - x_j``, ``wij = W_ij`` on the pair list ``(i, j)``, and
    ``pressure`` is the Tait pressure of the fluid particles. A particle whose
    summation density is below ``surface_pressure_threshold * rho0`` is a
    receiver; its pressure is replaced by

        p_i = max(0, sum_j (p_j + rho_j g.(r_i - r_j)) W_ij / sum_j W_ij)

    the first-order extrapolation of the bulk pressure to the receiver's
    position. With ``gravity = (0, -g)`` the body term is ``-g rho_j (y_i -
    y_j)``: it keeps a hydrostatic profile consistent with the extrapolation
    used for static wall particles, and vanishes for a drop relaxing in zero
    gravity.

    Two donor sets are available. ``"interior"`` lets only particles with a
    known (bulk, or previously extrapolated) pressure donate, so the surface
    value is extrapolated from the bulk instead of being averaged with the
    clamped zeros; it runs ``surface_pressure_layers`` passes, because on a
    convex surface the outermost particle has no bulk neighbour and needs the
    layer below it filled first. ``"all"`` is the literal formula, where every
    neighbour donates and one pass suffices.

    A receiver with no donor (``sum W = 0``) keeps its Tait pressure. This is a
    pressure *closure*: it changes neither the density nor the Tait law and adds
    no surface-tension force.
    """
    n = pressure.shape[0]
    free = rho < cfg.surface_pressure_threshold * cfg.rho0
    if not bool(free.any()):
        return pressure

    known = ~free
    p = pressure.clone()
    dy = delta[:, 1] if delta.shape[1] > 1 else torch.zeros_like(delta[:, 0])
    grav = cfg.gravity * dy
    literal = cfg.surface_pressure_donors == "all"
    layers = 1 if literal else max(1, cfg.surface_pressure_layers)

    for _ in range(layers):
        receive = ~known
        if not bool(receive.any()):
            break
        if literal:
            w_i = wij
            w_j = wij
        else:
            w_i = wij * known[j].to(wij.dtype)
            w_j = wij * known[i].to(wij.dtype)
        # receiver i, donor j: r_recv - r_donor = +delta
        src_i = p[j] - grav * rho[j]
        # receiver j, donor i: r_recv - r_donor = -delta
        src_j = p[i] + grav * rho[i]
        num = torch.zeros(n, dtype=p.dtype, device=p.device)
        den = torch.zeros(n, dtype=p.dtype, device=p.device)
        num = num.index_add(0, i, w_i * src_i)
        den = den.index_add(0, i, w_i)
        num = num.index_add(0, j, w_j * src_j)
        den = den.index_add(0, j, w_j)
        filled = receive & (den > 1.0e-30)
        p = torch.where(filled, (num / den.clamp_min(1.0e-30)).clamp_min(0.0), p)
        known = known | filled
    return p


def acoustic_courant(dt: float, cfg: Config, max_speed: float = 0.0) -> float:
    """Acoustic Courant number dt * (c0 + |v|_max) / h."""
    return dt * (cfg.sound_speed + max_speed) / (cfg.h_factor * cfg.dx)


def suggested_dt(cfg: Config, max_courant: float | None = None) -> float:
    """Largest fixed time step allowed by the acoustic Courant criterion.

    This is the bound at rest (``|v| = 0``). ``stable_dt`` is the same bound
    evaluated for a moving flow, and is what the adaptive step uses.
    """
    limit = cfg.max_courant if max_courant is None else max_courant
    return limit * cfg.h_factor * cfg.dx / cfg.sound_speed


def acoustic_dt_limit(cfg: Config, max_speed: float = 0.0) -> float:
    """Largest step with ``dt c0 / h <= max_courant``, adjusted for ``|v|``.

    The acoustic signal speed in a moving fluid is ``c0 + |v|``, so a step that
    satisfies the Courant condition at rest can violate it once the flow is fast:
    the dam-break surge reaches 20 % of ``c0``, which puts the true Courant 20 %
    above the nominal one.
    """
    return (cfg.max_courant * cfg.h_factor * cfg.dx
            / (cfg.sound_speed + max(0.0, max_speed)))


def stable_dt(cfg: Config, max_speed: float = 0.0) -> float:
    """Largest step allowed by *every* limit this module enforces.

    The same limits ``validate_config`` checks, evaluated for the current
    maximum speed instead of only at rest. Includes capillary time step limit
    when surface tension is active.
    """
    from .surface_tension import capillary_dt_limit
    return min(acoustic_dt_limit(cfg, max_speed),
               viscous_dt_limit(cfg),
               gravity_dt_limit(cfg),
               diffusion_dt_limit(cfg),
               capillary_dt_limit(cfg))


def next_dt(cfg: Config, dt: float, max_speed: float = 0.0) -> float:
    """Next adaptive step.

    Shrink immediately when the flow demands it, grow by at most
    ``cfg.dt_growth`` per step, and never exceed the configured ``dt``. The
    growth cap is what keeps the step from oscillating around the limit; the
    configured value is the cap because ``validate_config`` has already checked
    that it is stable at rest.

    ``cfg.dt_safety`` scales the limit down. The speed used here is the one at
    the start of the step, so a flow that accelerates hard inside the step can
    still exceed the limit if the step is placed exactly on it.
    """
    target = cfg.dt_safety * stable_dt(cfg, max_speed)
    grown = dt * cfg.dt_growth if cfg.dt_growth >= 1.0 else target
    return min(target, grown, cfg.dt)


# --------------------------------------------------------------------------- #
# Case setup
# --------------------------------------------------------------------------- #

def domain_top(cfg: Config) -> float:
    """Vertical extent of the computational box (free-surface headroom)."""
    return cfg.drop_center_y + cfg.drop_radius + 2.0 * cfg.dx


def hydrostatic_density(y: torch.Tensor, cfg: Config, surface: float | None = None
                        ) -> torch.Tensor:
    """Density of a resting column at height ``y``, from inverting the Tait law.

    ``p(y) = rho0 g (H - y)`` with ``p = B ((rho/rho0)^gamma - 1)`` gives
    ``rho(y) = rho0 (1 + rho0 g (H - y) / B)^(1/gamma)``.
    """
    bulk = cfg.rho0 * cfg.sound_speed**2 / cfg.gamma
    top = cfg.pool_depth if surface is None else surface
    depth = (top - y).clamp_min(0.0)
    return cfg.rho0 * (1.0 + cfg.rho0 * cfg.gravity * depth / bulk).pow(1.0 / cfg.gamma)


def lattice_kernel_sum(h: float, dx: float) -> float:
    """Discrete kernel sum ``sum_j W(|x_j - x_i|, h)`` over a *full* square lattice.

    A particle's summation density is ``rho_i = sum_j m_j W_ij``.  On a complete
    lattice of spacing ``dx`` with the lattice mass ``m = rho0 dx^2`` this gives
    ``rho0 * dx^2 * S``, not ``rho0``: the discrete sum of the kernel is not its
    integral ``1/dx^2``.  ``S`` is that sum, and ``dx^2 S - 1`` is the geometric
    offset -- it depends on ``h/dx`` alone, carries no scatter, and at the
    default ``h = 1.3 dx`` it is ``+5.88e-3`` (measured, not assumed, by
    ``tests/test_lattice_mass_calibration.py``).

    Evaluated in float64 over an integer offset stencil wide enough to cover the
    support radius ``2h``, so the result is deterministic and resolution
    independent for a fixed ``h/dx``.
    """
    if h <= 0.0 or dx <= 0.0:
        raise ValueError("h and dx must be positive")
    reach = int(math.ceil(2.0 * h / dx)) + 1
    offsets = torch.arange(-reach, reach + 1, dtype=torch.float64) * dx
    gx, gy = torch.meshgrid(offsets, offsets, indexing="xy")
    r = torch.sqrt(gx.square() + gy.square()).reshape(-1)
    return float(cubic_spline_kernel(r, h).sum())


def calibrated_particle_mass(cfg: "Config", dx: float | None = None,
                             h: float | None = None) -> float:
    """Lattice mass whose summation density is exactly ``rho0`` in the interior.

    ``m = rho0 / S`` removes the offset instead of letting the Tait law turn it
    into a spurious startup pressure.  With the uncorrected ``rho0 dx^2`` the
    interior starts at ``rho/rho0 = 1 + b``, so every interior particle carries
    ``B[(1+b)^gamma - 1]`` -- 2.4 kPa at ``c0 = 20 m/s`` with ``b = 5.88e-3``,
    which is 6.7x the 360 Pa Laplace signal of a 20 mm water drop and of the same
    order as the stagnation pressure of the impact case.  See
    ``docs/verification_lattice_mass_calibration.md``.
    """
    step = cfg.dx if dx is None else float(dx)
    smoothing = cfg.h_factor * step if h is None else float(h)
    return float(cfg.rho0 / lattice_kernel_sum(smoothing, step))


def lattice_mass_unit(cfg: "Config") -> float:
    """Particle mass of the regular lattice, calibrated unless disabled."""
    if cfg.density_calibration:
        return calibrated_particle_mass(cfg)
    return cfg.rho0 * cfg.dx * cfg.dx


def cell_centres(extent: float, dx: float, device: torch.device) -> torch.Tensor:
    """Cell centres of the regular lattice that fits *inside* ``[0, extent]``.

    The cell count is ``floor(extent / dx)``, not ``ceil``. ``arange(dx/2,
    extent, dx)`` emits a cell whenever its *centre* is still below ``extent``,
    so it produces ``ceil(extent / dx)`` cells and the last one hangs over the
    boundary by up to half a spacing. Against a static wall layer anchored half
    a spacing *outside* that boundary the overhanging column then sits
    ``< 1 dx`` from the wall particles instead of ``~1.5 dx``: at ``dx = 0.006``
    (``1/0.006 = 166.67``) the last fluid column landed at ``x = 0.999``, 0.67
    of a spacing from the wall column at ``x = 1.003``, so it counted the wall
    at full kernel weight and the run started 17 % over-dense. Flooring the
    count keeps the far column at ``(frac + 1) dx`` from the wall, with
    ``frac = extent - floor(extent/dx) dx``, i.e. strictly inside the kernel's
    near-wall shell. A lattice that does not fit is a discretisation defect,
    not a resolution choice; see docs/benchmarks/dam-break-lattice-clearance.md.
    """
    ratio = float(extent) / float(dx)
    count = int(math.floor(ratio + 1.0e-9))
    if count < 1:
        raise ValueError(
            f"dx={dx:g} is too coarse for an extent of {extent:g} "
            f"(only {ratio:.3f} cells fit)")
    return (torch.arange(count, device=device, dtype=torch.get_default_dtype())
            + 0.5) * dx


def pool_lattice(cfg: Config, device: torch.device) -> torch.Tensor:
    """Particles of the rectangular pool, on the lattice ``cell_centres`` builds.

    Kept separate from :func:`make_particles` because it is the part of the
    initial state that must fit inside the tank: the drop starts *above* the
    pool surface by construction (``make_particles`` rejects configurations
    where it would not).
    """
    xs = cell_centres(cfg.pool_width, cfg.dx, device)
    ys = cell_centres(cfg.pool_depth, cfg.dx, device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    return torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)


def make_particles(cfg: Config, device: torch.device):
    """Generate a rectangular pool and a circular drop on a regular lattice.

    The arrangement is deterministic: the solver contains no stochastic step,
    so no random seed is required. Returns ``(positions, mass)``.

    Both lattices are anchored on the tank: the pool columns are the cell
    centres of ``[0, pool_width] x [0, pool_depth]`` (so the lattice never
    overhangs a wall, see :func:`cell_centres`), and the drop is the subset of a
    lattice centred on ``drop_center_y`` that lies inside the impact circle.

    With ``cfg.hydrostatic_init`` the pool masses follow the analytical
    hydrostatic density profile; the drop is in free fall and keeps ``rho0``.
    """
    dx = cfg.dx
    if cfg.drop_center_y - cfg.drop_radius <= cfg.pool_depth:
        raise ValueError("drop must start above the pool surface")
    pool = pool_lattice(cfg, device)
    xs = cell_centres(cfg.pool_width, dx, device)

    drop_y = torch.arange(cfg.drop_center_y - cfg.drop_radius,
                          cfg.drop_center_y + cfg.drop_radius, dx, device=device)
    if drop_y.numel() == 0:
        raise ValueError("drop_radius is too small for the particle spacing")
    dxg, dyg = torch.meshgrid(xs, drop_y, indexing="xy")
    candidate = torch.stack((dxg.reshape(-1), dyg.reshape(-1)), dim=-1)
    center = torch.tensor([cfg.pool_width * 0.5, cfg.drop_center_y], device=device)
    drop = candidate[torch.linalg.vector_norm(candidate - center, dim=-1) <= cfg.drop_radius]
    if drop.shape[0] == 0:
        raise ValueError("drop discretization produced no particles")
    positions = torch.cat((pool, drop), dim=0)
    mass_unit = lattice_mass_unit(cfg)
    mass = torch.full((positions.shape[0],), mass_unit, device=device)
    if cfg.hydrostatic_init:
        # Scale the analytical profile by the same mass unit, so the calibrated
        # lattice and the hydrostatic profile are not two different lattices.
        pool_mass = hydrostatic_density(pool[:, 1], cfg) * (mass_unit / cfg.rho0)
        mass = torch.cat((pool_mass, mass[pool.shape[0]:]), dim=0)
    if cfg.calibrate_initial_mass:
        # Both lattices here are the square lattice of ``cell_centres``.
        from .initial_density import calibrate_mass
        mass = calibrate_mass(mass, dx, cfg.h_factor * dx, kind="square")
    return positions, mass


def wall_lattice(cfg: Config, device: torch.device,
                 top: float | None = None) -> torch.Tensor:
    """Static dummy wall particles on the bottom and both sides.

    Three layers with the fluid lattice spacing, placed half a spacing outside
    the fluid domain and extended around the corners. Wall particles use an
    extrapolated pressure and a Tait-consistent density, following eq. (11) of
    Adami, Hu & Adams (2012), *A generalized wall boundary condition for
    smoothed particle hydrodynamics*, J. Comput. Phys. 231:7057-7075:

        p_w = (sum_f p_f W + sum_f rho_f (g - a_w).(r_w - r_f) W) / sum_f W

    Both terms are evaluated; the walls are static, so ``a_w = 0``. They restore
    the kernel support that a fluid particle misses next to a wall, which is
    what makes the density summation usable near boundaries.
    """
    if cfg.wall_layers < 1:
        raise ValueError("wall_layers must be positive")
    dx, layers = cfg.dx, cfg.wall_layers
    top = domain_top(cfg) if top is None else float(top)
    span_x = torch.arange(-(layers - 0.5) * dx,
                          cfg.pool_width + (layers - 0.5) * dx, dx, device=device)
    columns = torch.arange(dx * 0.5, top, dx, device=device)
    parts = []
    for layer in range(1, layers + 1):
        y = torch.full_like(span_x[:1], dx * 0.5 - layer * dx)
        gx, gy = torch.meshgrid(span_x, y, indexing="xy")
        parts.append(torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1))
    for layer in range(1, layers + 1):
        for x in (dx * 0.5 - layer * dx, cfg.pool_width - dx * 0.5 + layer * dx):
            y = columns
            gx, gy = torch.meshgrid(torch.full_like(y[:1], x), y, indexing="xy")
            parts.append(torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1))
    return torch.cat(parts, dim=0)


def wall_mass(cfg: Config, count: int, device: torch.device) -> torch.Tensor:
    """Lattice mass of the static wall particles.

    The wall contributes to the fluid's density summation, so it has to use the
    same mass unit as the fluid; a calibrated fluid against an uncalibrated wall
    would put a ``b``-sized density step at the wall face.
    """
    return torch.full((count,), lattice_mass_unit(cfg), device=device)


# --------------------------------------------------------------------------- #
# Right-hand side
# --------------------------------------------------------------------------- #

def density_from_neighbor_pairs(pos, mass, h: float, pairs=None):
    """Density summation over unordered pairs, including each particle's self term."""
    if pos.ndim != 2 or mass.ndim != 1 or mass.shape[0] != pos.shape[0]:
        raise ValueError("pos must be (N, D) and mass must be (N,)")
    if pos.device != mass.device:
        raise ValueError("pos and mass must be on the same device")
    if not pos.is_floating_point() or not mass.is_floating_point():
        raise TypeError("pos and mass must be floating-point tensors")
    if not math.isfinite(float(h)) or h <= 0:
        raise ValueError("h must be finite and positive")
    if pairs is None:
        pairs = cell_linked_pairs(pos, 2.0 * h)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
        raise ValueError("pairs must be a long tensor with shape (pair_count, 2)")
    if pairs.device != pos.device:
        raise ValueError("pairs and pos must be on the same device")

    n = pos.shape[0]
    zero = torch.zeros(n, dtype=pos.dtype, device=pos.device)
    rho = mass * cubic_spline_kernel(zero, h)
    if pairs.numel() == 0:
        return rho
    i, j = pairs.unbind(dim=1)
    rij = torch.linalg.vector_norm(pos[i] - pos[j], dim=1)
    wij = cubic_spline_kernel(rij, h)
    rho = rho.index_add(0, i, mass[j] * wij)
    rho = rho.index_add(0, j, mass[i] * wij)
    return rho


def drop_wall_wall_pairs(pairs: torch.Tensor, fluid_count: int) -> torch.Tensor:
    """Remove pairs in which both particles are wall particles.

    Positions are ordered fluid-first, wall-after, so a pair ``(i, j)`` with
    ``i >= fluid_count`` and ``j >= fluid_count`` touches no fluid particle.
    Such a pair can only contribute to wall density and wall pressure, and both
    of those are discarded: the wall pressure is extrapolated *from* the fluid,
    and the force on a static particle is never integrated. Keeping them is
    therefore pure waste -- 23 % of the pairs in the default impact case.
    """
    if pairs.numel() == 0:
        return pairs
    i, j = pairs.unbind(dim=1)
    usable = (i < fluid_count) | (j < fluid_count)
    if bool(usable.all()):
        return pairs
    return pairs[usable]


def rhs(pos, vel, mass, cfg: Config, pairs=None, wall=None, dt=None,
        wall_vel=None, wall_accel=None, state=None, split: bool = False,
        wrap_width: float | None = None, nu_field: torch.Tensor | None = None,
        density_offset: torch.Tensor | None = None, wall_plane_y=None,
        rho0_field: torch.Tensor | None = None,
        wall_mass_field: torch.Tensor | None = None):
    """Compute WCSPH RHS with pair-based compact-support interactions.

    ``density_offset`` is an optional material reference correction in kg/m³,
    added to the raw density sum before diffusion and the equation of state.

    ``rho0_field`` is an optional per-particle reference density (shape
    ``(n,)``) handed to the Tait equation of state, enabling two-fluid WCSPH
    (each particle measured against its own rest density). ``None`` keeps the
    scalar ``cfg.rho0`` reference and the historical result.

    ``wall_mass_field`` is an optional per-wall-particle mass (shape
    ``(nw,)``). The default ``wall_mass(cfg, nw, ...)`` gives every wall site
    the single-fluid lattice mass, which is only correct when one fluid touches
    the wall; in a two-fluid case (e.g. a closed lock-exchange channel) the
    wall mass must match the adjacent fluid, otherwise the wall inflates or
    deflates the neighbouring summation density and the Tait law turns the
    offset into a spurious pressure. ``None`` keeps the historical behaviour.

    ``state`` is an optional mutable dict carrying the cross-step scalar of the
    compression regularization (``AverageCompression``'s
    ``InverseReferenceCompression``).  Without it a
    ``density_regularization="compression"`` call is the *first* step of a run
    (the scalar still at its registered value 1); a driver that integrates over
    time must hand the same dict to every step.

    ``wall`` is an optional ``(W, D)`` tensor of static wall particles. When it
    is given, wall particles contribute to the fluid density summation, their
    pressure is extrapolated from neighbouring fluid pressure, and they exert
    pressure forces on the fluid. Viscosity acts between fluid particles and,
    when ``cfg.wall_friction > 0``, also between fluid particles and the static
    wall particles (whose velocity is zero), which imposes a no-slip tangential
    condition.

    ``dt`` is the step used by the diffusive density term. It defaults to
    ``cfg.dt``; an adaptive run passes the step it is actually taking, so the
    operator is not silently applied for a step that never happened.

    ``wall_vel`` and ``wall_accel`` describe a *moving* wall: a wavemaker paddle,
    whose particles translate rigidly with a prescribed motion
    (:mod:`tensorsph.wave_flume`). ``wall_vel`` enters the wall/fluid viscosity
    term (so ``wall_friction > 0`` means no-slip against the wall's own motion,
    not against rest) and ``wall_accel`` enters the wall-pressure extrapolation,
    where Adami et al. (2012, eq. 11) uses ``(g - a_w).(r_w - r_f)``. Both
    default to ``None``, which is the static-wall case and reproduces the
    previous numbers bit for bit.

    ``wall_plane_y`` optionally supplies horizontal boundary ordinates for
    tangential viscous extrapolation. Mark other sites with NaN. The fit
    uses wet-side particle samples and the prescribed physical wall speed.

    ``wrap_width`` makes the ``x`` direction periodic with that period: every
    pair separation is reduced to its minimum image,
    ``dx - L round(dx / L)``, before the kernel is evaluated. Nothing else
    changes -- the density summation, the wall extrapolation and the viscous
    terms all see the same wrapped separations, so the operator is exactly
    translation invariant in ``x`` instead of being truncated by a side wall.
    ``None`` (the default) is the previous code path, bit for bit; a caller
    that keeps a cached pair list must make sure every physical interaction
    within the support is in it, because the pair list is *not* rebuilt here
    (see :func:`tensorsph.lake_at_rest.periodic_pairs`).

    ``nu_field`` overrides the constant ``cfg.viscosity`` with a per-particle
    *kinematic* viscosity, shape ``(n,)``. It exists so a generalised-Newtonian
    closure (:mod:`tensorsph.rheology`) can drive this operator: the fluid/fluid
    pair value is the arithmetic mean of the two particles' viscosities, and a
    fluid/wall pair uses the fluid partner's value, which is the right rule for
    a mirror ghost because that ghost *is* the image of the same fluid particle.
    The wall blend factor (``cfg.wall_friction``) multiplies it as before, so the
    no-slip mechanism is untouched. ``None`` (the default) is the constant path,
    bit for bit; ``nu_field = full(n, cfg.viscosity)`` reproduces it as well,
    which ``tests/test_case_poiseuille_powerlaw.py`` pins.

    Returns ``(rho, pressure, acceleration)`` for the fluid particles.
    """
    h = cfg.h_factor * cfg.dx
    n = pos.shape[0]
    step_dt = cfg.dt if dt is None else float(dt)
    if pos.shape[1] != 2:
        raise ValueError(
            f"rhs implements 2-D smoothing only, got {pos.shape[1]} dimensions")
    if wall is None:
        all_pos, all_mass, nw = pos, mass, 0
    else:
        if wall.ndim != 2 or wall.shape[1] != pos.shape[1]:
            raise ValueError("wall must be (W, D) with the same D as pos")
        if wall.device != pos.device or wall.dtype != pos.dtype:
            raise ValueError("wall must share pos device and dtype")
        nw = wall.shape[0]
        all_pos = torch.cat((pos, wall), dim=0)
        if wall_mass_field is None:
            wall_mass_vec = wall_mass(cfg, nw, pos.device)
        else:
            wall_mass_vec = wall_mass_field
        all_mass = torch.cat((mass, wall_mass_vec), dim=0)

    if pairs is None:
        pairs = cell_linked_pairs(all_pos, 2.0 * h)
        # A freshly built list still contains wall-wall pairs; drop them before
        # paying for them. A cached list is filtered when it is built.
        pairs = drop_wall_wall_pairs(pairs, n)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
        raise ValueError("pairs must be a long tensor with shape (pair_count, 2)")
    if pairs.device != pos.device:
        raise ValueError("pairs and pos must be on the same device")
    if nu_field is not None:
        if not torch.is_tensor(nu_field) or nu_field.shape != (n,):
            raise ValueError(
                f"nu_field must be a tensor of shape ({n},), got "
                f"{None if not torch.is_tensor(nu_field) else tuple(nu_field.shape)}")
        if nu_field.device != pos.device or nu_field.dtype != pos.dtype:
            raise ValueError("nu_field must share pos device and dtype")
        if not bool(torch.isfinite(nu_field).all()):
            raise ValueError("nu_field must be finite")
        if bool((nu_field < 0).any()):
            raise ValueError("nu_field must be non-negative")
    if rho0_field is not None:
        if not torch.is_tensor(rho0_field) or rho0_field.shape != (n,):
            raise ValueError(
                f"rho0_field must be a tensor of shape ({n},), got "
                f"{None if not torch.is_tensor(rho0_field) else tuple(rho0_field.shape)}")
        if rho0_field.device != pos.device or rho0_field.dtype != pos.dtype:
            raise ValueError("rho0_field must share pos device and dtype")
        if not bool(torch.isfinite(rho0_field).all()):
            raise ValueError("rho0_field must be finite")
        if bool((rho0_field <= 0).any()):
            raise ValueError("rho0_field must be strictly positive")
    if wall_mass_field is not None:
        if wall is None:
            raise ValueError("wall_mass_field requires wall particles")
        if not torch.is_tensor(wall_mass_field) or wall_mass_field.shape != (nw,):
            raise ValueError(
                f"wall_mass_field must be a tensor of shape ({nw},), got "
                f"{None if not torch.is_tensor(wall_mass_field) else tuple(wall_mass_field.shape)}")
        if wall_mass_field.device != pos.device or wall_mass_field.dtype != pos.dtype:
            raise ValueError("wall_mass_field must share pos device and dtype")
        if not bool(torch.isfinite(wall_mass_field).all()):
            raise ValueError("wall_mass_field must be finite")
        if bool((wall_mass_field <= 0).any()):
            raise ValueError("wall_mass_field must be strictly positive")

    zero = torch.zeros(n, dtype=pos.dtype, device=pos.device)
    rho_all = torch.zeros(n + nw, dtype=pos.dtype, device=pos.device)
    rho_all[:n] = mass * cubic_spline_kernel(zero, h)

    gravity = torch.zeros_like(pos)
    if pos.shape[1] > 1:
        gravity[:, 1] = -cfg.gravity

    if pairs.numel() == 0:
        rho = rho_all[:n].clamp_min(0.1 * cfg.rho0)
        result = (rho, tait_pressure(rho, cfg, rho0_field), gravity)
        if split:
            return (*result, {"reaction": pos.new_zeros((nw, pos.shape[1])),
                              "face_pressure": pos.new_zeros(nw)})
        return result

    i, j = pairs.unbind(dim=1)
    delta = all_pos[i] - all_pos[j]
    if wrap_width is not None:
        width = float(wrap_width)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError("wrap_width must be a positive finite length")
        delta = torch.stack(
            (delta[:, 0] - width * torch.round(delta[:, 0] / width),
             delta[:, 1]), dim=1)
    distance = torch.linalg.vector_norm(delta, dim=1)
    wij, grad_w = pair_kernels(delta, h)

    rho_all = rho_all.index_add(0, i, all_mass[j] * wij)
    rho_all = rho_all.index_add(0, j, all_mass[i] * wij)
    rho = rho_all[:n].clamp_min(0.1 * cfg.rho0)

    if density_offset is not None:
        if density_offset.shape != rho.shape or density_offset.device != rho.device:
            raise ValueError("density_offset must match the fluid particles")
        if density_offset.dtype != rho.dtype:
            raise ValueError("density_offset must have the fluid dtype")
        if cfg.density_regularization != "none" or cfg.density_renormalization:
            raise ValueError("density_offset requires unnormalised summation density")
        rho = (rho + density_offset).clamp_min(0.1 * cfg.rho0)

    if cfg.boundary_consistent_density and cfg.density_regularization != "none":
        # The compression regularizer *replaces* the summation density from a
        # reference volume, so an additive wall-mass correction would double
        # count the boundary support it already models.
        raise ValueError(
            "boundary_consistent_density corrects the summation density and "
            "cannot be combined with density_regularization != 'none'")

    if cfg.density_renormalization:
        # Shepard normalization of the summation density. Only the *truncation*
        # of the support is removed: on a complete lattice sum_j W_ij is S_full
        # and the factor is exactly 1, which is what the calibrated mass already
        # assumes.
        kernel_total = torch.zeros(n + nw, dtype=pos.dtype, device=pos.device)
        kernel_total = kernel_total.index_add(0, i, wij)
        kernel_total = kernel_total.index_add(0, j, wij)
        kernel_total[:n] = kernel_total[:n] + cubic_spline_kernel(zero, h)
        rho = (rho * (lattice_kernel_sum(h, cfg.dx)
                     / kernel_total[:n].clamp_min(1.0e-12))).clamp_min(0.1 * cfg.rho0)

    if cfg.density_diffusion > 0.0:
        # Fluid-fluid pairs only: the wall density is extrapolated from the
        # fluid, so diffusing into it would feed the extrapolation back into
        # the solved field.
        fluid_only = (i < n) & (j < n)
        radial = -(delta[fluid_only] * grad_w[fluid_only]).sum(dim=1)
        scale = (2.0 * cfg.density_diffusion * cfg.sound_speed
                 * cfg.h_factor * cfg.dx)
        rate = rate_from_positions(
            all_pos[:n], rho, mass, delta[fluid_only], grad_w[fluid_only],
            radial, distance[fluid_only].square(),
            (i[fluid_only], j[fluid_only]), scale,
            form=cfg.density_diffusion_form,
            eigenvalue_floor=cfg.density_diffusion_eigenvalue_floor)
        rho = (rho + step_dt * rate).clamp_min(0.1 * cfg.rho0)

    if cfg.density_regularization != "none":
        if cfg.density_regularization != "compression":
            raise ValueError(
                f"unknown density_regularization {cfg.density_regularization!r};"
                " expected 'none' or 'compression'")
        if cfg.density_renormalization:
            raise ValueError(
                "density_regularization='compression' replaces the summation "
                "density; combining it with density_renormalization would "
                "normalise an already-normalised field")
        if cfg.compression_regularization_rule not in COMPRESSION_RULES:
            raise ValueError(
                f"unknown compression_regularization_rule "
                f"{cfg.compression_regularization_rule!r}; expected one of "
                f"{COMPRESSION_RULES}")
        if cfg.compression_normalization not in COMPRESSION_NORMALIZATIONS:
            raise ValueError(
                f"unknown compression_normalization "
                f"{cfg.compression_normalization!r}; expected one of "
                f"{COMPRESSION_NORMALIZATIONS}")
        if cfg.density_diffusion > 0.0:
            raise ValueError(
                "density_regularization='compression' and density_diffusion are "
                "two different ways of obtaining the density (an overwrite and "
                "an integrated rate); pick one")
        vol_ref = all_mass / cfg.rho0
        w_self = float(cubic_spline_kernel(zero, h)[0])
        regularizer = None if state is None else state.get("compression")
        if regularizer is None:
            regularizer = CompressionRegularization(
                rule=cfg.compression_regularization_rule,
                normalization=cfg.compression_normalization)
        comp_sum = compression_summation(
            vol_ref, w_self, pairs, wij, n,
            inverse_reference_compression=(regularizer.inverse_reference_compression
                                           if cfg.compression_normalization
                                           == "reference_mean" else 1.0))
        # AverageCompression: the reduce writes the scalar *after* step 1 has
        # consumed it, exactly as the reference dynamics list does.
        written, comp_counted = average_inverse_reference_compression(comp_sum)
        regularizer.inverse_reference_compression = written
        compression = regularize_compression(
            comp_sum, cfg.compression_regularization_rule)
        rho = (compression * cfg.rho0).clamp_min(0.1 * cfg.rho0)
        if state is not None:
            state["compression"] = regularizer
            state["compression_counted"] = comp_counted

    pressure = tait_pressure(rho, cfg, rho0_field)
    if cfg.surface_pressure_closure:
        # The closure extrapolates between fluid particles only: the wall
        # pressure is extrapolated separately below (Adami et al. eq. 11), and a
        # wall index would be out of range in the fluid-sized arrays here.
        fluid_only = (i < n) & (j < n)
        pressure = free_surface_pressure(
            pos, rho, pressure, delta[fluid_only], wij[fluid_only],
            i[fluid_only], j[fluid_only], cfg)

    if nw:
        bulk = cfg.rho0 * cfg.sound_speed**2 / cfg.gamma
        # Only fluid/wall pairs extrapolate wall pressure. Instead of selecting
        # those pairs with boolean masks (which costs 12 full pair-level copies
        # in this function), gather with a clamped index and zero the weight of
        # every non-crossing pair: identical numbers, fewer kernel launches.
        i_fluid = i < n
        crossing = i_fluid != (j < n)
        fluid_idx = torch.where(i_fluid, i, j)
        wall_idx = (torch.where(i_fluid, j, i) - n).clamp_(0, nw - 1)
        weight = torch.where(crossing, wij, torch.zeros_like(wij))
        zeros = torch.zeros(nw, dtype=pos.dtype, device=pos.device)

        # Adami et al. (2012) eq. (11) carries a body-force term next to the
        # kernel-weighted pressure average:
        #   p_w = (sum_f p_f W + sum_f rho_f (g - a_w).(r_w - r_f) W) / sum_f W
        # The walls are static (a_w = 0), so with g = (0, -gravity) the extra
        # contribution is -gravity * (y_w - y_f) * rho_f * W. Dropping it, as
        # earlier versions did, makes the wall pressure the average of the
        # neighbouring fluid pressure instead of its extrapolation to the wall
        # face, which biases the bottom row low by half a spacing.
        dy = torch.where(i_fluid, -delta[:, 1], delta[:, 1])
        body = -cfg.gravity * dy
        if wall_accel is not None:
            # Accelerating wall: Adami et al. (2012) eq. (11) is written in the
            # wall's frame, so the body term is (g - a_w).(r_w - r_f).
            if wall_accel.shape != (nw, pos.shape[1]):
                raise ValueError("wall_accel must be (wall_count, pos.shape[1])")
            if wall_accel.device != pos.device or wall_accel.dtype != pos.dtype:
                raise ValueError("wall_accel must share pos device and dtype")
            dx_wall = torch.where(i_fluid, -delta[:, 0], delta[:, 0])
            body = body - (wall_accel[wall_idx, 0] * dx_wall
                           + wall_accel[wall_idx, 1] * dy)

        def extrapolate_wall(pressure_vec, rho_vec):
            """Wall-face pressure (Adami eq. 11) and EOS density from a fluid field."""
            source = torch.cat((pressure_vec, zeros))[fluid_idx]
            if cfg.gravity != 0.0:
                source = source + torch.cat((rho_vec, zeros))[fluid_idx] * body
            numerator = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
            numerator = numerator.index_add(0, wall_idx, source * weight)
            denominator = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
            denominator = denominator.index_add(0, wall_idx, weight)
            p_wall = (numerator / denominator.clamp_min(1.0e-30)).clamp_min(0.0)
            rho_wall = (cfg.rho0 * (p_wall / bulk + 1.0).pow(1.0 / cfg.gamma)
                        ).clamp_min(cfg.rho0)
            return p_wall, rho_wall

        wall_pressure, wall_density = extrapolate_wall(pressure, rho)

        if cfg.boundary_consistent_density:
            # Second pass. The wall particles enter the fluid's *summation*
            # density, but they carried the nominal lattice mass, i.e. rho0 dx^2,
            # whatever pressure the fluid extrapolates onto them. Under a stiff
            # Tait law the mismatch is amplified: at c0 = 20 m/s, gamma = 7 the
            # bulk modulus is 57 kPa, so a 0.3 % density step becomes a 30 %
            # pressure step, and a hydrostatic column then supports only ~74 %
            # of its own weight at its floor (docs/force_from_fluid/README.md,
            # measured). Feeding the extrapolated wall density back into the
            # summation removes the step. The summation is linear in the masses,
            # so the correction is one index_add over the crossing pairs, not a
            # second kernel sweep.
            wall_mass_old = all_mass[n:]
            delta_mass = wall_mass_old * (wall_density / cfg.rho0) - wall_mass_old
            correction = torch.zeros(n, dtype=pos.dtype, device=pos.device)
            correction = correction.index_add(
                0, fluid_idx[crossing],
                delta_mass[wall_idx[crossing]] * wij[crossing])
            rho = (rho + correction).clamp_min(0.1 * cfg.rho0)
            pressure = tait_pressure(rho, cfg, rho0_field)
            # The wall face pressure is re-extrapolated from the corrected
            # fluid field, so both sides of the interface use one state.
            wall_pressure, wall_density = extrapolate_wall(pressure, rho)

        pressure_all = torch.cat((pressure, wall_pressure))
        density_all = torch.cat((rho, wall_density))
    else:
        pressure_all, density_all = pressure, rho

    if nw:
        if wall_vel is None:
            wall_speed = torch.zeros((nw, pos.shape[1]), dtype=pos.dtype,
                                     device=pos.device)
        else:
            if wall_vel.shape != (nw, pos.shape[1]):
                raise ValueError("wall_vel must be (wall_count, pos.shape[1])")
            if wall_vel.device != pos.device or wall_vel.dtype != pos.dtype:
                raise ValueError("wall_vel must share pos device and dtype")
            wall_speed = wall_vel
        if wall_plane_y is not None and cfg.wall_friction > 0.:
            if wall_plane_y.shape != (nw,):
                raise ValueError("wall_plane_y must give one plane ordinate per wall site")
            # Fit u_x(y) = U_wall + slope * (y - y_plane) at each ghost.
            # NaN marks bodies and end walls that retain their supplied velocity.
            selected = crossing & torch.isfinite(wall_plane_y[wall_idx])
            f, g = fluid_idx[selected], wall_idx[selected]
            d = pos[f, 1] - wall_plane_y[g]
            ghost_depth = wall[g, 1] - wall_plane_y[g]
            w = wij[selected] * (d * ghost_depth < 0)
            numerator = zeros.index_add(0, g, w * d * (vel[f, 0] - wall_speed[g, 0]))
            moment = zeros.index_add(0, g, w * d.square())
            # Limit amplification when the only wet sample grazes the plane.
            floor = zeros.index_add(0, g, w) * (0.1 * cfg.dx)**2
            slope = numerator / torch.maximum(moment, floor).clamp_min(torch.finfo(pos.dtype).tiny)
            wall_speed = wall_speed.clone()
            wall_speed[:, 0] += slope * (wall[:, 1] - wall_plane_y).nan_to_num()
        all_vel = torch.cat((vel, wall_speed))
    else:
        all_vel = vel

    pressure_term = (pressure_all[i] / density_all[i].square()
                     + pressure_all[j] / density_all[j].square())
    pair_pressure = pressure_term[:, None] * grad_w

    acc = torch.zeros((n + nw, pos.shape[1]), dtype=pos.dtype, device=pos.device)
    acc = acc.index_add(0, i, -all_mass[j, None] * pair_pressure)
    acc = acc.index_add(0, j, all_mass[i, None] * pair_pressure)
    acc_pressure = acc[:n]

    # ``split=True`` additionally reports, per wall particle, the force the
    # fluid exerts on it (Newton's third law applied to the very same pair
    # term above). This is the "force from fluid" the FSI coupling needs and
    # what :mod:`tensorsph.force_from_fluid` audits; it is computed only when
    # asked for, so no published number moves.
    wall_loads = None
    if split:
        wall_reaction = torch.zeros((nw, pos.shape[1]), dtype=pos.dtype,
                                    device=pos.device)
        face_pressure = torch.zeros(nw, dtype=pos.dtype, device=pos.device)
        if nw:
            # ``acc`` above is a per-unit-mass acceleration, so the force on the
            # fluid side of a crossing pair is ``m_i * acc``; Newton's third law
            # then gives the force on the wall particle as
            # ``m_i m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW`` (sign flipped).
            pair_mass = all_mass[i] * all_mass[j]
            sign = torch.where(i_fluid, -1.0, 1.0).to(pos.dtype)
            wall_reaction = wall_reaction.index_add(
                0, wall_idx,
                (-sign[:, None] * pair_mass[:, None] * pair_pressure
                 * crossing[:, None].to(pos.dtype)))

    # Viscosity acts on fluid-fluid pairs and, when a no-slip wall is asked
    # for, on fluid-wall pairs with a blend factor. Wall-wall pairs never
    # contribute (the wall is static), so the mask only has to separate
    # fluid-fluid from fluid-wall.
    fluid_pair = (i < n) & (j < n)
    if nu_field is None:
        visc_nu = cfg.viscosity
    else:
        nu_pad = torch.cat((nu_field, nu_field.new_zeros(nw)))
        visc_nu = torch.where(
            fluid_pair,
            0.5 * (nu_pad[i] + nu_pad[j]),
            torch.where(i < n, nu_pad[i], nu_pad[j]))
    if nw and cfg.wall_friction > 0.0:
        crossing = torch.logical_xor(i < n, j < n)
        blend = (fluid_pair.to(pos.dtype)
                 + cfg.wall_friction * crossing.to(pos.dtype))
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * visc_nu * blend)[:, None]
    elif nw:
        visc_scale = (VISCOUS_LAPLACIAN_FACTOR * visc_nu
                      * fluid_pair.to(pos.dtype))[:, None]
    else:
        visc_scale = VISCOUS_LAPLACIAN_FACTOR * visc_nu
        if nu_field is not None:
            visc_scale = visc_scale[:, None]
    dv = all_vel[i] - all_vel[j]
    denom = distance.square() + 0.01 * h * h
    laplace_weight = torch.relu(-(delta * grad_w).sum(dim=1)) / denom
    visc_i = (-visc_scale * dv
              * (all_mass[j] / density_all[j] * laplace_weight)[:, None])
    visc_j = (visc_scale * dv
              * (all_mass[i] / density_all[i] * laplace_weight)[:, None])
    acc_visc = torch.zeros((n + nw, pos.shape[1]), dtype=pos.dtype,
                           device=pos.device)
    acc_visc = acc_visc.index_add(0, i, visc_i)
    acc_visc = acc_visc.index_add(0, j, visc_j)

    if split and nw and cfg.wall_friction > 0.0:
        # A no-slip wall also exchanges momentum by friction; it belongs to the
        # force from fluid, otherwise the budget below would show a leak that
        # is really a term the caller forgot to count.
        visc_fluid = torch.where(i_fluid[:, None], visc_i, visc_j)
        fluid_mass = torch.where(i_fluid, all_mass[i], all_mass[j])
        wall_reaction = wall_reaction.index_add(
            0, wall_idx,
            -visc_fluid * fluid_mass[:, None] * crossing[:, None].to(pos.dtype))

    # Surface tension (CSF model) - only if coefficient > 0
    acc_st_total = torch.zeros((n, pos.shape[1]), dtype=pos.dtype, device=pos.device)
    if cfg.surface_tension_coefficient > 0.0:
        from .surface_tension import compute_surface_tension_force
        # Use fluid-only pairs for surface tension (wall particles don't have surface)
        fluid_mask = (i < n) & (j < n)
        if fluid_mask.any():
            fluid_pairs = pairs[fluid_mask]
            acc_st_total = compute_surface_tension_force(
                pos, rho, mass, fluid_pairs, cfg, wall=wall)

    acc_total = acc_pressure + acc_visc[:n] + acc_st_total + gravity
    if split:
        if nw:
            face_pressure = wall_pressure
        wall_loads = {"reaction": wall_reaction, "face_pressure": face_pressure}
        return rho, pressure, acc_total, wall_loads
    return rho, pressure, acc_total



def rhs_all_pairs(pos, vel, mass, cfg: Config, dt=None,
                  rho0_field: torch.Tensor | None = None):
    """Dense O(N^2) reference implementation used for regression comparisons.

    This is an independent formulation of the same physics with full pairwise
    matrices. It does not support wall particles; it exists so that changes to
    the production (neighbour-pair) path can be checked against a second
    implementation.
    """
    h = cfg.h_factor * cfg.dx
    step_dt = cfg.dt if dt is None else float(dt)
    delta = pos[:, None, :] - pos[None, :, :]
    r = torch.linalg.vector_norm(delta, dim=-1)
    w = cubic_spline_kernel(r, h)
    rho = (w * mass[None, :]).sum(dim=1).clamp_min(0.1 * cfg.rho0)
    if cfg.density_diffusion > 0.0:
        grad_w_dense = cubic_spline_gradient(delta, h)
        radial = -(delta * grad_w_dense).sum(dim=-1)
        coupling = ((rho[:, None] - rho[None, :]) * radial
                    / (r.square() + 1.0e-12))
        scale = 2.0 * cfg.density_diffusion * cfg.sound_speed * cfg.h_factor * cfg.dx
        rate = -scale * (mass[None, :] / rho[None, :] * coupling).sum(dim=1)
        rho = (rho + step_dt * rate).clamp_min(0.1 * cfg.rho0)
    pressure = tait_pressure(rho, cfg, rho0_field)
    if cfg.surface_pressure_closure:
        dense_i, dense_j = torch.nonzero(w > 0.0, as_tuple=True)
        pressure = free_surface_pressure(
            pos, rho, pressure, delta[dense_i, dense_j],
            w[dense_i, dense_j], dense_i, dense_j, cfg)
    grad_w = cubic_spline_gradient(delta, h)
    pressure_term = (
        pressure[:, None] / rho[:, None].square()
        + pressure[None, :] / rho[None, :].square()
    )
    acc_pressure = -(mass[None, :, None] * pressure_term[:, :, None] * grad_w).sum(dim=1)

    # Symmetric, regularized laminar-viscosity approximation.
    dv = vel[:, None, :] - vel[None, :, :]
    denom = r.square() + 0.01 * h * h
    laplace_weight = torch.relu(-(delta * grad_w).sum(dim=-1)) / denom
    mu_weight = (mass[None, :] / rho[None, :]) * laplace_weight
    acc_visc = -(VISCOUS_LAPLACIAN_FACTOR * cfg.viscosity
                 * (dv * mu_weight[:, :, None]).sum(dim=1))
    gravity = torch.zeros_like(pos)
    if pos.shape[1] > 1:
        gravity[:, 1] = -cfg.gravity
    return rho, pressure, acc_pressure + acc_visc + gravity


# --------------------------------------------------------------------------- #
# Boundary handling
# --------------------------------------------------------------------------- #

def boundary_box(cfg: Config, top: float | None = None):
    """Physical extents of the fluid box as ``(x_min, x_max, y_min, y_max)``."""
    height = domain_top(cfg) if top is None else float(top)
    if cfg.boundary == "wall":
        return 0.0, cfg.pool_width, 0.0, height
    margin = 0.5 * cfg.dx
    return margin, cfg.pool_width - margin, margin, height


def apply_boundary(pos, vel, cfg: Config, top: float | None = None) -> int:
    """Keep particles inside the box and count crossings.

    The clamp is a safety net, not a boundary condition. With
    ``boundary="wall"`` the wall particles are expected to hold the fluid, so a
    non-zero return value means the wall model was bypassed. The normal
    velocity component is zeroed on contact, which avoids injecting energy
    into the fluid; tangential motion is left free (free slip).
    """
    x_min, x_max, y_min, y_max = boundary_box(cfg, top)
    tolerance = 0.25 * cfg.dx  # small excursions are normal wall repulsion
    low_x = pos[:, 0] < x_min - tolerance
    high_x = pos[:, 0] > x_max + tolerance
    low_y = pos[:, 1] < y_min - tolerance
    high_y = pos[:, 1] > y_max + tolerance
    pos[:, 0] = pos[:, 0].clamp(x_min, x_max)
    pos[:, 1] = pos[:, 1].clamp(y_min, y_max)
    vel[:, 0] = torch.where(low_x | high_x, torch.zeros_like(vel[:, 0]), vel[:, 0])
    vel[:, 1] = torch.where(low_y | high_y, torch.zeros_like(vel[:, 1]), vel[:, 1])
    return int((low_x | high_x | low_y | high_y).sum().item())


# --------------------------------------------------------------------------- #
# Run orchestration
# --------------------------------------------------------------------------- #

def validate_config(cfg: Config) -> None:
    if cfg.dx <= 0 or cfg.dt <= 0 or cfg.h_factor <= 0:
        raise ValueError("dx, dt, and h_factor must be positive")
    if cfg.rho0 <= 0 or cfg.sound_speed <= 0 or cfg.gamma <= 0:
        raise ValueError("rho0, sound_speed, and gamma must be positive")
    if cfg.steps < 0 or cfg.output_every <= 0:
        raise ValueError("steps must be non-negative and output_every must be positive")
    if cfg.pool_width <= 0 or cfg.pool_depth <= 0 or cfg.drop_radius <= 0:
        raise ValueError("pool dimensions and drop_radius must be positive")
    if cfg.boundary not in ("wall", "clamp"):
        raise ValueError("boundary must be 'wall' or 'clamp'")
    if not 0.0 < cfg.max_courant <= 1.0:
        raise ValueError("max_courant must be in (0, 1]")
    if cfg.max_density_error <= 0 or cfg.max_mach <= 0:
        raise ValueError("max_density_error and max_mach must be positive")
    if cfg.pair_skin_factor < 0:
        raise ValueError("pair_skin_factor must be non-negative")
    if not 0.0 <= cfg.wall_friction <= 1.0:
        raise ValueError("wall_friction must be in [0, 1]")
    if cfg.density_diffusion < 0.0:
        raise ValueError("density_diffusion must be non-negative")
    if cfg.density_diffusion_form not in DENSITY_DIFFUSION_FORMS:
        raise ValueError(
            "density_diffusion_form must be one of "
            f"{DENSITY_DIFFUSION_FORMS}, got {cfg.density_diffusion_form!r}")
    if not 0.0 <= cfg.density_diffusion_eigenvalue_floor < 1.0:
        raise ValueError("density_diffusion_eigenvalue_floor must be in [0, 1)")
    if cfg.csf_curvature not in ("mls", "fit_quadratic", "fit_circle"):
        raise ValueError(
            "csf_curvature must be 'mls', 'fit_quadratic' or 'fit_circle', "
            f"got {cfg.csf_curvature!r}")
    if cfg.csf_delta_normalization not in ("legacy", "local_range"):
        raise ValueError(
            "csf_delta_normalization must be 'legacy' or 'local_range', "
            f"got {cfg.csf_delta_normalization!r}")
    if cfg.csf_scheme not in ("consistent", "legacy"):
        raise ValueError(
            f"csf_scheme must be 'consistent' or 'legacy', got {cfg.csf_scheme!r}")
    if not math.isfinite(cfg.dt_growth) or cfg.dt_growth < 1.0:
        # A growth factor below 1 would shrink the step every time the flow did
        # not demand it, which is not "adaptive", it is a user error.
        raise ValueError("dt_growth must be finite and at least 1.0")
    if not 0.0 < cfg.dt_safety <= 1.0:
        raise ValueError("dt_safety must be in (0, 1]")
    courant = acoustic_courant(cfg.dt, cfg)
    if courant > cfg.max_courant * (1.0 + 1.0e-9):
        raise ValueError(
            f"dt={cfg.dt:g} gives acoustic Courant {courant:.3f} > max_courant "
            f"{cfg.max_courant:g}; use dt <= {suggested_dt(cfg):.3e} s"
        )
    viscosity_limit = viscous_dt_limit(cfg)
    if cfg.dt > viscosity_limit * (1.0 + 1.0e-9):
        raise ValueError(
            f"dt={cfg.dt:g} exceeds the viscous limit {viscosity_limit:.3e} s "
            f"(viscosity={cfg.viscosity:g}, h={cfg.h_factor * cfg.dx:g}); the "
            f"explicit Laplacian is unstable above it"
        )
    gravity_limit = gravity_dt_limit(cfg)
    if cfg.dt > gravity_limit * (1.0 + 1.0e-9):
        raise ValueError(
            f"dt={cfg.dt:g} exceeds the gravity limit {gravity_limit:.3e} s"
        )
    diffusion_limit = diffusion_dt_limit(cfg)
    if cfg.dt > diffusion_limit * (1.0 + 1.0e-9):
        raise ValueError(
            f"dt={cfg.dt:g} exceeds the density-diffusion limit "
            f"{diffusion_limit:.3e} s (delta={cfg.density_diffusion:g})"
        )


def viscous_dt_limit(cfg: Config, safety: float = 0.125) -> float:
    """Largest step the explicit viscous term tolerates: ``safety*h^2/nu``.

    The acoustic Courant condition alone does not bound the viscous operator.
    A configuration can satisfy it and still diverge: with ``viscosity = 1`` and
    the default ``dt`` the impact case reaches 53 % density compression and
    Mach 1.2, and ``viscosity = 2`` reaches 1.6e4 % before fail-fast stops it.
    The Morris/ESPHS form used here is a standard explicit Laplacian, for which
    ``dt <= 0.125 h^2 / nu`` is the usual stability bound.
    """
    h = cfg.h_factor * cfg.dx
    if cfg.viscosity <= 0.0:
        return float("inf")
    return safety * h * h / cfg.viscosity


def diffusion_dt_limit(cfg: Config, safety: float = 0.125) -> float:
    """Largest explicit step for the diffusive density term.

    ``delta c0 h`` plays the role of a diffusivity for the density field, so the
    same stability bound as for the viscous operator applies.
    """
    if cfg.density_diffusion <= 0.0:
        return float("inf")
    h = cfg.h_factor * cfg.dx
    return safety * h / (cfg.density_diffusion * cfg.sound_speed)


def gravity_dt_limit(cfg: Config, safety: float = 0.25) -> float:
    """Largest step that still resolves free fall over one smoothing length."""
    if cfg.gravity <= 0.0:
        return float("inf")
    return safety * math.sqrt(cfg.h_factor * cfg.dx / cfg.gravity)


def nominal_fall_time(cfg: Config, pos: torch.Tensor) -> float | None:
    """Free-fall time from the drop's lowest row to the pool surface.

    Derived from the discretised particles rather than the nominal radii, so the
    value matches what the run actually does.
    """
    if pos.numel() == 0 or pos.shape[1] < 2:
        return None
    pool = pos[pos[:, 1] <= cfg.pool_depth]
    drop = pos[pos[:, 1] > cfg.pool_depth]
    if pool.numel() == 0 or drop.numel() == 0:
        return None
    gap = float(drop[:, 1].min() - pool[:, 1].max())
    if gap <= 0.0:
        return 0.0
    return math.sqrt(2.0 * gap / cfg.gravity)


def _source_revision() -> dict | None:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True,
                                timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True, check=True,
                                    timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None
    return {"git_commit": commit, "worktree_dirty": dirty}


def evaluate_acceptance(rows, cfg: Config, boundary_events: int,
                        extremes: dict | None = None) -> list[dict]:
    """Evaluate the run against explicit, recorded numerical criteria.

    ``extremes`` are maxima accumulated over **every** integration step:
    ``peak_rho_compression``, ``peak_speed`` and ``peak_courant``. Diagnostics
    are only written every ``output_every`` steps, so judging stability from
    ``rows`` alone can miss an overshoot that happens between two output
    points. When ``extremes`` is omitted (a caller that only has diagnostics),
    the values fall back to the sampled rows and the criterion records that
    population.
    """
    sampled_compression = max(row["rho_max"] / cfg.rho0 - 1.0 for row in rows)
    sampled_speed = max(row["max_speed"] for row in rows)
    sampled_courant = max(row["courant_number"] for row in rows)
    if extremes is None:
        population = "sampled_rows"
        worst_compression, worst_speed = sampled_compression, sampled_speed
        worst_courant = sampled_courant
    else:
        population = "all_steps"
        worst_compression = float(extremes["peak_rho_compression"])
        worst_speed = float(extremes["peak_speed"])
        worst_courant = float(extremes["peak_courant"])
    worst_mach = worst_speed / cfg.sound_speed
    finite = all(all(math.isfinite(value) for value in row.values()) for row in rows)

    def criterion(identifier, metric, measured, threshold, unit, comparison,
                  scope=population):
        if comparison == ">=":
            passed = measured >= threshold
        else:
            passed = measured <= threshold
        return {
            "id": identifier, "metric": metric, "measured": measured,
            "threshold": threshold, "unit": unit, "comparison": comparison,
            "population": scope, "result": "pass" if passed else "fail",
        }

    criteria = [
        criterion("finite_state", "all diagnostics finite", 1.0 if finite else 0.0,
                  1.0, "bool", ">=", "sampled_rows"),
        criterion("density_compression", "max(rho/rho0 - 1)", worst_compression,
                  cfg.max_density_error, "1", "<="),
        criterion("mach_number", "max|v| / c0", worst_mach, cfg.max_mach, "1", "<="),
        criterion("acoustic_courant", "max dt(c0+|v|)/h", worst_courant,
                  cfg.max_courant, "1", "<="),
    ]
    escape = criterion("boundary_escape", "particles clamped beyond the box",
                       float(boundary_events), 0.0, "count", "<=",
                       "all_steps")
    if cfg.boundary == "clamp":
        # The coordinate clamp *is* the boundary condition here, so exceeding
        # the box is expected behaviour rather than a failure.
        escape["result"] = "not_evaluated"
    criteria.append(escape)
    return criteria


def _json_number(value: float) -> float | None:
    """``inf`` is not JSON; an absent limit is recorded as null."""
    return value if math.isfinite(value) else None


def _write_manifest(out: Path, cfg: Config, device: torch.device, initial_n: int,
                    rows, criteria, boundary_events: int, wall_count: int,
                    failure: str | None, fall_time: float | None,
                    cache: PairListCache | None = None,
                    extremes: dict | None = None) -> dict:
    numerical = ("fail" if any(c["result"] == "fail" for c in criteria)
                 else "pass")
    metadata = {
        "case": "droplet_impact_2d_wcsph",
        "solver": {"name": "tensorsph", "version": __version__,
                   "revision": _source_revision()},
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__, "device": str(device)},
        "initial_particle_count": int(initial_n),
        "wall_particle_count": int(wall_count),
        "config": cfg.__dict__,
        "derived": {"smoothing_length": cfg.h_factor * cfg.dx,
                    "suggested_dt": suggested_dt(cfg),
                    "viscous_dt_limit": _json_number(viscous_dt_limit(cfg)),
                    "gravity_dt_limit": _json_number(gravity_dt_limit(cfg)),
                    "diffusion_dt_limit": _json_number(diffusion_dt_limit(cfg)),
                    "acoustic_courant": acoustic_courant(cfg.dt, cfg),
                    "drop_free_fall_time": fall_time,
                    "simulated_time": extremes["simulated_time"],
                    "adaptive_dt": cfg.adaptive_dt,
                    "dt_min": extremes["dt_min"],
                    "dt_max": extremes["dt_max"]},
        "statuses": {
            "software_execution": "failed" if failure else "success",
            "numerical_verification": numerical,
            "physical_validation": "not_evaluated",
        },
        "acceptance": {"criteria": criteria},
        "performance": {
            "pair_skin": 0.0 if cache is None else cache.skin,
            "pair_rebuilds": 0 if cache is None else cache.rebuilds,
            "pair_reuses": 0 if cache is None else cache.reuses,
            "mean_steps_per_rebuild": (
                None if cache is None or cache.rebuilds == 0
                else (cache.rebuilds + cache.reuses) / cache.rebuilds),
            "wall_wall_pairs_pruned": 0 if cache is None else cache.pruned,
        },
        "sampling": {
            "diagnostic_rows": len(rows),
            "output_every": cfg.output_every,
            "extrema_population": ("all_steps" if extremes is not None
                                   else "sampled_rows"),
            "extrema": extremes,
        },
        "diagnostics": {"rows": len(rows),
                        "boundary_clamp_events": int(boundary_events),
                        "first_step": rows[0] if rows else None,
                        "last_step": rows[-1] if rows else None},
        "failure": failure,
        "notes": [
            "Execution success is not evidence of physical accuracy.",
            "No surface-tension model is included; free-surface pressure is "
            "clamped to zero, which suppresses tensile instability but is not "
            "a capillary model.",
            "Walls are static dummy particles with the Adami et al. (2012) "
            "pressure extrapolation (both the kernel-weighted average and the "
            "body-force term) and a Tait-consistent density, with free-slip "
            "viscosity. Hydrostatic accuracy is measured in "
            "docs/benchmarks/hydrostatic.md, not assumed.",
            "physical_validation is not_evaluated: no reference experiment is "
            "compared against yet.",
        ],
    }
    text = json.dumps(metadata, indent=2)
    (out / "run_manifest.json").write_text(text)
    return metadata


from .registry import capability  # noqa: E402  (capability registry, m25063)


@capability(
    id="sph.solver.wcsp",
    kind="solver",
    maturity="developing",
    wired=True,
    tested=True,
    verified=False,
    test_path="tests/test_droplet_impact.py",
    evidence={"grade": "MECHANICS", "note": "core WCSPH solver (droplet impact demo); conservation/stability mechanics only, no analytic error band"},
    endpoint="cli:python -m tensorsph",
)
def run(cfg: Config, output: str | Path, plot: bool = True):
    """Run the case, write artifacts, and enforce numerical acceptance gates.

    Artifacts (diagnostics CSV, snapshots, run manifest, plot) are written even
    when a criterion fails, so a failed run can be inspected. If
    ``cfg.fail_fast`` is set, a violated criterion raises
    :class:`SimulationUnstableError` after the artifacts are on disk.

    Snapshots are written as they are produced and the plot reads back a
    subsample, so memory stays independent of ``steps``. Rendering the plot
    costs about 1.5 s (matplotlib import plus save); ``plot=False`` skips it
    when only the numbers matter.
    """
    validate_config(cfg)
    device = resolve_device(cfg.device)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)

    pos, mass = make_particles(cfg, device)
    x_min, x_max, y_min, y_max = boundary_box(cfg)
    if (pos[:, 0].min() < x_min or pos[:, 0].max() > x_max
            or pos[:, 1].min() < y_min or pos[:, 1].max() > y_max):
        raise ValueError("initial particle arrangement leaves the computational box")
    wall = wall_lattice(cfg, device) if cfg.boundary == "wall" else None

    h = cfg.h_factor * cfg.dx
    initial_n = pos.shape[0]
    cache = (PairListCache(2.0 * h, cfg.pair_skin_factor * h,
                           fluid_count=initial_n)
             if cfg.pair_skin_factor > 0 else None)
    # One buffer for the fluid and the wall particles: rebuilt never, rewritten
    # every step, so the solver does not allocate two concatenations per step.
    all_pos = (torch.cat((pos, wall), dim=0) if wall is not None else pos)

    vel = torch.zeros_like(pos)
    pos_initial = pos.clone()
    rows: list[dict] = []
    snapshot_steps: list[int] = []
    boundary_events = 0
    failure: str | None = None
    # Maxima over every step, not just the steps that write a diagnostic row.
    dtype, dev = pos.dtype, pos.device
    peak_compression = torch.zeros((), dtype=torch.float64, device=dev)
    peak_speed = torch.zeros((), dtype=dtype, device=dev)
    # Courant is a product of the step and the speed of that same step, so it is
    # accumulated per step instead of from two independent maxima. With a fixed
    # step the two agree; with an adaptive one they would not.
    peak_courant = torch.zeros((), dtype=torch.float64, device=dev)
    dt = cfg.dt
    elapsed = 0.0
    dt_min = dt
    dt_max = dt
    # Each diagnostic row reports the step that produced it, so
    # ``time[n] - time[n-1] == dt[n]``. The first row has no preceding step and
    # reports the configured ``dt``.
    last_step_dt = cfg.dt
    # ``cfg.steps`` at ``cfg.dt`` is the requested simulated time. With a fixed
    # step that is simply ``cfg.steps`` iterations; with an adaptive one the
    # same physical time needs more, so the loop runs to the time and the step
    # count becomes an outcome. The cap keeps a mis-specified case from running
    # forever, and hitting it is reported as a failure rather than truncated.
    target_time = cfg.steps * cfg.dt
    time_tolerance = 1.0e-12 * max(1.0, target_time)
    max_steps = (cfg.steps if not cfg.adaptive_dt
                 else 4 * cfg.steps + 1000)
    finished = False

    for step in range(max_steps + 1):
        if cache is not None:
            if wall is not None:
                all_pos[:initial_n] = pos
            pairs, _ = cache.get(all_pos)
        else:
            pairs = None
        # The step to be taken from this state, decided before the right-hand
        # side so that the diffusive density term uses the same ``dt`` as the
        # integration. The last adaptive step is clipped to land exactly on the
        # requested time instead of overshooting it by up to one step.
        step_dt = dt if not cfg.adaptive_dt else min(dt, target_time - elapsed)
        rho, pressure, acc = rhs(pos, vel, mass, cfg, wall=wall, pairs=pairs,
                                 dt=step_dt)
        state_finite = bool(torch.isfinite(pos).all() and torch.isfinite(vel).all()
                            and torch.isfinite(rho).all() and torch.isfinite(acc).all())
        if not state_finite and failure is None:
            failure = f"non-finite state at step {step}"
        # Reduce first, then rescale in float64. ``(rho / rho0).max() - 1``
        # evaluates the quotient elementwise in the density's own precision,
        # where rho/rho0 sits at 1.0 and loses ~6e-8 absolute -- 5e-4 relative
        # on a compression of 1e-4. That is enough for the all-steps extremum to
        # come out *below* the value a diagnostic row recorded at the same step.
        peak_compression = torch.maximum(
            peak_compression, rho.max().double() / cfg.rho0 - 1.0)
        speed = (torch.linalg.vector_norm(vel, dim=-1) if vel.numel()
                 else torch.zeros(0, dtype=dtype, device=dev))
        if speed.numel():
            peak_speed = torch.maximum(peak_speed, speed.max())
        courant_now = acoustic_courant(dt, cfg, float(speed.max()) if speed.numel() else 0.0)
        peak_courant = torch.maximum(
            peak_courant, torch.tensor(courant_now, dtype=torch.float64))

        final = (step == cfg.steps if not cfg.adaptive_dt
                 else elapsed >= target_time - time_tolerance)
        if step % cfg.output_every == 0 or final:
            accel = torch.linalg.vector_norm(acc, dim=-1)
            momentum = (mass[:, None] * vel).sum(dim=0)
            max_speed = float(speed.max()) if speed.numel() else 0.0
            rows.append({
                "step": step,
                "time": step * cfg.dt if not cfg.adaptive_dt else elapsed,
                "dt": last_step_dt,
                "particle_count": int(pos.shape[0]),
                "mass_total": float(mass.sum()),
                "momentum_x": float(momentum[0]),
                "momentum_y": float(momentum[1]) if momentum.numel() > 1 else 0.0,
                "rho_min": float(rho.min()), "rho_max": float(rho.max()),
                "rho_mean": float(rho.mean()),
                "rho_max_relative_error": max(abs(float(rho.min()) / cfg.rho0 - 1.0),
                                              abs(float(rho.max()) / cfg.rho0 - 1.0)),
                "pressure_min": float(pressure.min()),
                "pressure_max": float(pressure.max()),
                "max_speed": max_speed,
                "max_acceleration": float(accel.max()) if accel.numel() else 0.0,
                "mach_number": max_speed / cfg.sound_speed,
                "courant_number": acoustic_courant(cfg.dt, cfg, max_speed),
                "kinetic_energy": float(0.5 * (mass[:, None] * vel.square()).sum()),
                "y_min": float(pos[:, 1].min()), "y_max": float(pos[:, 1].max()),
            })
            torch.save({"step": step,
                        "time": step * cfg.dt if not cfg.adaptive_dt else elapsed,
                        "position": pos.detach().cpu(), "density": rho.detach().cpu(),
                        "boundary": cfg.boundary},
                       out / f"particles_{step:06d}.pt")
            snapshot_steps.append(step)

        if final or not state_finite:
            finished = final
            break
        # Semi-implicit Euler with explicit boundary handling.
        vel = vel + step_dt * acc
        if cfg.transport_velocity == "on":
            v_ref = (cfg.transport_velocity_v_ref
                     if cfg.transport_velocity_v_ref is not None
                     else cfg.sound_speed)
            vol = mass / rho
            delta_v = transport_velocity_correction(
                pos, vol, h, dt=step_dt, v_ref=v_ref,
                strength=cfg.transport_velocity_strength)
            pos = pos + step_dt * (vel + delta_v)
        else:
            pos = pos + step_dt * vel
        boundary_events += apply_boundary(pos, vel, cfg)
        elapsed += step_dt
        last_step_dt = step_dt
        if cfg.adaptive_dt:
            dt = next_dt(cfg, dt, float(speed.max()) if speed.numel() else 0.0)
            dt_min = min(dt_min, dt)
            dt_max = max(dt_max, dt)

    if not finished and failure is None:
        failure = (f"the adaptive step did not reach {target_time:g} s within "
                   f"{max_steps} steps")
    extremes = {
        "peak_rho_compression": float(peak_compression),
        "peak_speed": float(peak_speed),
        "peak_courant": float(peak_courant),
        "simulated_time": cfg.steps * cfg.dt if not cfg.adaptive_dt else elapsed,
        "dt_min": dt_min, "dt_max": dt_max,
    }
    criteria = evaluate_acceptance(rows, cfg, boundary_events, extremes=extremes)
    _write_manifest(out, cfg, device, initial_n, rows, criteria, boundary_events,
                    0 if wall is None else wall.shape[0], failure,
                    nominal_fall_time(cfg, pos_initial), cache, extremes)

    with (out / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if plot:
        _plot(out, cfg, snapshot_steps)

    if cfg.fail_fast:
        failed = [c for c in criteria if c["result"] == "fail"]
        if failure or failed:
            detail = failure or ", ".join(
                f"{c['id']}={c['measured']:.4g} (limit {c['threshold']:g})"
                for c in failed)
            raise SimulationUnstableError(
                f"numerical acceptance failed: {detail}; artifacts in {out}")
    return rows


def _plot(out: Path, cfg: Config, steps, max_frames: int = 12) -> None:
    """Render up to ``max_frames`` snapshot files that are already on disk."""
    if not steps:
        return
    steps = list(steps)
    if len(steps) > max_frames:  # keep the panel width readable for long runs
        stride = math.ceil(len(steps) / max_frames)
        steps = steps[::stride]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn(
            "matplotlib is not installed; skipping particle_snapshots.png. "
            "Install it with: pip install \"tensorsph[plot]\"",
            RuntimeWarning, stacklevel=2)
        return
    frames = []
    for step in steps:
        payload = torch.load(out / f"particles_{step:06d}.pt")
        # The snapshot carries its own clock: with an adaptive step, ``step``
        # and time are no longer proportional.
        frames.append((payload["time"], payload["position"], payload["density"]))
    _, _, _, y_max = boundary_box(cfg)
    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 4),
                             squeeze=False)
    sc = None
    for ax, (time, xyz, density) in zip(axes[0], frames):
        sc = ax.scatter(xyz[:, 0].tolist(), xyz[:, 1].tolist(),
                        c=density.tolist(), s=5, cmap="viridis",
                        vmin=0.9 * cfg.rho0, vmax=1.05 * cfg.rho0)
        ax.set_title(f"t={time:.4f} s")
        ax.set_xlim(0, cfg.pool_width)
        ax.set_ylim(0, y_max)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    if sc is not None:
        fig.colorbar(sc, ax=axes.ravel().tolist(), label="density (kg/m³)")
    fig.savefig(out / "particle_snapshots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

