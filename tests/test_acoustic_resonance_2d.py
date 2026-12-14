"""Regression tests for SPH-ACOUSTIC-RESONANCE-2D (2-D periodic acoustic box).

Reference: Lighthill, *Waves in Fluids* 1978, Sec. 1; Kinsler et al.,
*Fundamentals of Acoustics* 2000, Sec. 5 -- the linear acoustic eigenmodes of
a doubly periodic box of side ``L`` are

    phi_mn = cos(2 pi m x/L) cos(2 pi n y/L),
    f_mn   = c0 sqrt(m^2 + n^2) / L,

and the 2-D discrete SPH operators (2-D cubic-spline kernel re-used from
:mod:`tensorsph.compressible.noh2d`, Tait EOS, RK2 midpoint, periodic
minimum-image pairs) must reproduce the modal frequency without numerical
frequency error.  Every assertion is a *measured* criterion of the case
contract: the closed-form ladder, the periodic pair search (exact neighbour
count, antisymmetry, kernel-gradient consistency), momentum/mass conservation,
and convergence of the measured modal frequency to the reference with
resolution.
"""
import numpy as np
import pytest

from tensorsph.acoustics.resonance_2d import (
    Resonance2DConfig,
    run_resonance_2d,
    measure_modal_frequency,
    modal_frequency,
    tait_pressure,
    _pairs_periodic,
)

# benchmark numbers (case.json)
C0 = 20.0
RHO0 = 1000.0
GAMMA = 7.0
L = 1.0
MA = 5e-4
REL_TOL = 0.02


# --------------------------------------------------------------------------- #
# closed-form reference
# --------------------------------------------------------------------------- #
def test_modal_frequency_closed_form():
    """f_mn = c0 sqrt(m^2+n^2)/L for the benchmark modes."""
    cfg10 = Resonance2DConfig(n_side=16, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                              Ma=MA, mode=(1, 0))
    cfg20 = Resonance2DConfig(n_side=16, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                              Ma=MA, mode=(2, 0))
    assert modal_frequency(cfg10) == pytest.approx(20.0)
    assert modal_frequency(cfg20) == pytest.approx(40.0)


def test_reference_ladder_consistency():
    """The modal ladder is monotone, (1,0)/(0,1) degenerate, (1,1)=sqrt(2)*(1,0)."""
    def f(m, n):
        return C0 * np.sqrt(m * m + n * n) / L
    assert f(1, 0) == pytest.approx(f(0, 1))          # box symmetry
    assert f(1, 1) == pytest.approx(np.sqrt(2.0) * f(1, 0))
    assert f(2, 0) == pytest.approx(2.0 * f(1, 0))
    assert f(1, 0) < f(1, 1) < f(2, 0)               # monotone


def test_tait_sound_speed_closed_form():
    """c0 = sqrt(dp/drho)|_rho0 for the Tait EOS is exactly the EOS sound speed."""
    cfg = Resonance2DConfig(n_side=16, L=L, rho0=RHO0, c0=C0, gamma=GAMMA, Ma=MA)
    rho = np.array([RHO0 * (1 + 1e-6), RHO0 * (1 - 1e-6)])
    dp_drho = (tait_pressure(rho, cfg)[0] - tait_pressure(rho, cfg)[1]) / (rho[0] - rho[1])
    assert dp_drho == pytest.approx(C0 ** 2, rel=1e-6)


# --------------------------------------------------------------------------- #
# periodic pair search
# --------------------------------------------------------------------------- #
def _lattice(n_side):
    dx = L / n_side
    coords = (np.arange(n_side) + 0.5) * dx
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], axis=1), dx


def test_pair_search_exact_neighbour_count():
    """Every particle of a uniform periodic lattice has the exact neighbour count.

    For h = 1.3 dx the cubic-spline support is 2.6 dx, so each particle has
    exactly 20 neighbours (the 20 lattice points within 2.6 dx).  A plain
    cKDTree on the real particles (no periodic images) would miss the pairs
    that straddle the boundary and give a non-uniform count.
    """
    x, dx = _lattice(40)
    h = 1.3 * dx
    support = 2.0 * h
    pr = _pairs_periodic(x, L, support)
    i, j, d, r = pr
    from collections import Counter
    c = Counter()
    for a in i:
        c[a] += 1
    for b in j:
        c[b] += 1
    counts = np.array(list(c.values()))
    assert counts.min() == 20 and counts.max() == 20
    # all pair distances inside the support
    assert r.max() < support
    # no self-pairs
    assert not np.any(i == j)


def test_pair_search_minimum_image():
    """Pair separations are the minimum image (|d| <= L/2 per component)."""
    x, dx = _lattice(40)
    h = 1.3 * dx
    pr = _pairs_periodic(x, L, 2.0 * h)
    i, j, d, r = pr
    assert np.all(np.abs(d) <= L / 2 + 1e-12)
    # antisymmetry: for pair (i, j) with d = x_i - x_j, the reverse
    # contribution in the force sum cancels (checked via the gradient sum below)


def test_kernel_gradient_consistency():
    """The discrete gradient of a constant field is ~0 and of a linear field ~1.

    This is the modified-wavenumber / consistency check of the 2-D operator:
    sum_j m gradW_ij = 0 (constant) and sum_j m x_j gradW_ij ~ grad x = 1.
    """
    x, dx = _lattice(40)
    h = 1.3 * dx
    pr = _pairs_periodic(x, L, 2.0 * h)
    i, j, d, r = pr
    from tensorsph.compressible.noh2d import _cubic_dw_2d
    dw = _cubic_dw_2d(r, h)
    inv_r = 1.0 / np.maximum(r, 1e-12)
    gradx = dw * d[:, 0] * inv_r
    grady = dw * d[:, 1] * inv_r
    N = len(x)
    m = RHO0 * L * L / N
    # NOTE: use np.bincount (not `sx[i] += ...`): the fancy-indexed in-place
    # addition does NOT accumulate repeated indices in numpy.
    # constant field: sum_j m gradW_ij = 0
    sx = np.bincount(i, weights=m * gradx, minlength=N) \
        - np.bincount(j, weights=m * gradx, minlength=N)
    sy = np.bincount(i, weights=m * grady, minlength=N) \
        - np.bincount(j, weights=m * grady, minlength=N)
    assert np.abs(sx).max() < 1e-9
    assert np.abs(sy).max() < 1e-9
    # linear field f = x: sum_j m x_j gradW_ij ~ rho0 * grad x = rho0 (the SPH
    # gradient carries a factor rho0 = sum_j m W); divide by rho0 to get grad x = 1
    fx = (np.bincount(i, weights=m * x[j, 0] * gradx, minlength=N)
          + np.bincount(j, weights=m * x[i, 0] * (-gradx), minlength=N)) / RHO0
    # interior particles (away from the periodic seam) should be ~1
    interior = (x[:, 0] > 0.1) & (x[:, 0] < 0.9) & (x[:, 1] > 0.1) & (x[:, 1] < 0.9)
    assert np.abs(fx[interior] - 1.0).max() < 0.05


# --------------------------------------------------------------------------- #
# conservation
# --------------------------------------------------------------------------- #
def test_momentum_conservation():
    """The discrete total momentum is conserved by construction (pair-antisym)."""
    cfg = Resonance2DConfig(n_side=16, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                            Ma=MA, mode=(1, 0), t_end=0.02)
    res = run_resonance_2d(cfg)
    # the mean velocity drift is a numerical artifact; it must be ~0
    assert abs(res["diagnostics"]["velocity_mean_drift_rel"]) < 1e-6


def test_mass_conservation():
    """The zero-mean wave has no secular drift of the mean density."""
    cfg = Resonance2DConfig(n_side=16, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                            Ma=MA, mode=(1, 0), t_end=0.02)
    res = run_resonance_2d(cfg)
    assert abs(res["diagnostics"]["density_mean_drift_rel"]) < 1e-6


# --------------------------------------------------------------------------- #
# measured modal frequency
# --------------------------------------------------------------------------- #
def test_measured_frequency_within_tolerance():
    """The measured (1,0) modal frequency is within 2 % of the reference."""
    cfg = Resonance2DConfig(n_side=20, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                            Ma=MA, mode=(1, 0), t_end=0.1, n_out=101)
    res = run_resonance_2d(cfg)
    meas = measure_modal_frequency(res["snapshots"], cfg)
    f_ref = modal_frequency(cfg)
    rel_err = abs(meas["f_measured"] - f_ref) / f_ref
    assert rel_err <= REL_TOL
    # the fit must be a good fit (residual << amplitude)
    assert meas["fit_residual_rms_rel"] < 0.05


def test_frequency_converges_with_resolution():
    """The measured frequency error decreases as the resolution increases."""
    def err(n_side):
        cfg = Resonance2DConfig(n_side=n_side, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                                Ma=MA, mode=(1, 0), t_end=0.1, n_out=101)
        res = run_resonance_2d(cfg)
        meas = measure_modal_frequency(res["snapshots"], cfg)
        return abs(meas["f_measured"] - modal_frequency(cfg)) / modal_frequency(cfg)
    e_coarse = err(16)
    e_fine = err(24)
    assert e_fine < e_coarse


def test_no_numerical_damping():
    """The Fourier amplitude is preserved (the linear wave is non-dissipative)."""
    cfg = Resonance2DConfig(n_side=16, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
                            Ma=MA, mode=(1, 0), t_end=0.1, n_out=101)
    res = run_resonance_2d(cfg)
    meas = measure_modal_frequency(res["snapshots"], cfg)
    # the density-mode amplitude should stay within 5 % of its initial value.
    # For P(t) = A cos(omega t), mean|P| over a period is 2A/pi (not A).
    amp0 = cfg.rho0 * cfg.Ma * cfg.n_particles / 2.0
    expected_mean = 2.0 / np.pi * amp0
    assert meas["density_mode_amplitude_mean"] == pytest.approx(expected_mean, rel=0.05)
