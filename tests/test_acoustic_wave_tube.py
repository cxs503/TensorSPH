"""Regression tests for SPH-ACOUSTIC-WAVE-TUBE (1-D periodic linear acoustic wave).

Reference: Lighthill, *Waves in Fluids* 1978, Sec. 1; Kinsler et al.,
*Fundamentals of Acoustics* 2000, Sec. 5 -- the linear acoustic wave
``p(x,t) = p0 cos(kx - omega t)`` with ``omega = c0 k`` propagates at the EOS
sound speed ``c0 = sqrt(dp/drho)|_rho0`` of the Tait EOS
``p = B[(rho/rho0)^gamma - 1]``, ``B = rho0 c0^2/gamma``.

Every assertion is a *measured* criterion of the case contract: the discrete
SPH operators (pressure gradient + Tait EOS + particle motion) must reproduce
the acoustic dispersion relation without numerical phase error -- wave speed
within 2 % of ``c0`` at the benchmark resolutions, convergence of the speed
error with ``lambda/dx``, no numerical damping (Fourier amplitude preserved),
and no secular drift of the zero-mean wave (mass/momentum conservation).
"""
import numpy as np
import pytest

from tensorsph.acoustics.wave_tube import (
    WaveTubeConfig,
    run_wave_tube,
    measure_wave_speed,
    tait_pressure,
    linear_sound_speed,
)

# benchmark numbers (case.json)
C0 = 20.0
RHO0 = 1000.0
GAMMA = 7.0
L = 1.0
MA = 5e-4
T_END = 0.1  # 2 periods
REL_TOL = 0.02


def _run(res: int, **kw) -> dict:
    cfg = WaveTubeConfig(
        n_particles=res, L=L, rho0=RHO0, c0=C0, gamma=GAMMA,
        Ma=MA, t_end=T_END, **kw,
    )
    run = run_wave_tube(cfg)
    return cfg, run, measure_wave_speed(run["snapshots"], cfg)


# ---------------------------------------------------------------------------
# closed-form references
# ---------------------------------------------------------------------------
def test_linear_sound_speed_closed_form():
    """c0 = sqrt(dp/drho)|_rho0 for the Tait EOS is exactly the EOS sound speed."""
    cfg = WaveTubeConfig(n_particles=40, L=L, rho0=RHO0, c0=C0, gamma=GAMMA, Ma=MA)
    assert linear_sound_speed(cfg) == pytest.approx(C0)
    # numerical check: dp/drho at rho0 from the Tait law
    rho = np.array([RHO0 * (1 + 1e-6), RHO0 * (1 - 1e-6)])
    dp_drho = (tait_pressure(rho, cfg)[0] - tait_pressure(rho, cfg)[1]) / (rho[0] - rho[1])
    assert dp_drho == pytest.approx(C0**2, rel=1e-6)


def test_reference_period_and_omega():
    """Closed-form period T = L/c0 and angular frequency omega = c0 k."""
    cfg = WaveTubeConfig(n_particles=40, L=L, rho0=RHO0, c0=C0, gamma=GAMMA, Ma=MA)
    assert cfg.period == pytest.approx(0.05)
    assert cfg.omega == pytest.approx(125.6637, rel=1e-4)


# ---------------------------------------------------------------------------
# wave-speed measurement (the primary gate)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("res", [40, 80])
def test_wave_speed_within_tolerance(res):
    """The discrete SPH wave propagates at c0 within the 2% tolerance."""
    cfg, run, meas = _run(res)
    rel_err = (meas["c_measured"] - C0) / C0
    assert abs(rel_err) <= REL_TOL, (
        f"res={res}: c_measured={meas['c_measured']:.6f} m/s, "
        f"rel_err={rel_err * 100:.4f}% > {REL_TOL * 100:.0f}%"
    )
    # the measured angular frequency matches omega = c0 k
    assert meas["omega_measured"] == pytest.approx(cfg.omega, rel=REL_TOL)


def test_wave_speed_converges_with_resolution():
    """|rel_err| decreases as lambda/dx increases (no spurious offset)."""
    errs = []
    for res in [20, 40, 80]:
        _, _, meas = _run(res)
        errs.append(abs((meas["c_measured"] - C0) / C0))
    assert errs[0] > errs[1] > errs[2], f"errors not monotone: {errs}"
    # the finest resolution is within 1%
    assert errs[2] < 0.01


# ---------------------------------------------------------------------------
# non-dissipative / conservative properties
# ---------------------------------------------------------------------------
def test_no_numerical_damping():
    """The Fourier amplitude of the k-mode is preserved (no AV, no decay)."""
    cfg, run, meas = _run(40)
    # initial amplitude of P_k = drho * N / 2
    amp0 = cfg.density_amplitude * cfg.n_particles / 2.0
    assert meas["fourier_amplitude_min"] == pytest.approx(amp0, rel=1e-3)
    assert meas["fourier_amplitude_max"] == pytest.approx(amp0, rel=1e-3)


def test_zero_mean_drift():
    """The zero-mean wave has no secular density/velocity drift (conservation)."""
    cfg, run, _ = _run(40)
    d = run["diagnostics"]
    assert abs(d["density_mean_drift_rel"]) < 1e-6
    assert abs(d["velocity_mean_drift_rel"]) < 1e-12


def test_phase_error_small():
    """The phase-fit residual (numerical phase error) is < 0.5% of the total phase."""
    cfg, run, meas = _run(40)
    total_phase = cfg.omega * T_END  # 2 periods = 12.57 rad
    assert meas["phase_fit_residual_rad"] / total_phase < 0.005


def test_deterministic():
    """Same seed -> bit-identical result (regular lattice, no RNG in the loop)."""
    cfg1, run1, _ = _run(40, seed=0)
    cfg2, run2, _ = _run(40, seed=1)
    x1 = np.array([s["x"] for s in run1["snapshots"]])
    x2 = np.array([s["x"] for s in run2["snapshots"]])
    assert np.array_equal(x1, x2)


def test_modified_wavenumber_consistent_with_wave_speed():
    """First-principles check: the measured wave-speed error is explained by
    the discrete SPH gradient's modified wavenumber (independent of the time
    integration).  For a smooth kernel the discrete gradient is slightly weaker
    than the analytic one (``k_eff/k < 1``), which is exactly the sign and
    magnitude of the measured ``c < c0`` error -- so the benchmark result is a
    genuine numerical-dispersion effect, not an artifact of the measurement.
    """
    from tensorsph.acoustics.wave_tube import _forces
    for res in [40, 80]:
        cfg = WaveTubeConfig(n_particles=res, L=L, rho0=RHO0, c0=C0,
                             gamma=GAMMA, Ma=MA)
        x = np.arange(res, dtype=np.float64) * cfg.dx
        rho = RHO0 + cfg.density_amplitude * np.cos(cfg.k * x)
        v = np.zeros(res)
        a, _ = _forces(x, rho, v, cfg)
        # analytic acceleration for the linearised Tait EOS:
        #   p' = rho0 c0^2 (drho/rho0),  a = -(1/rho0) dp'/dx = c0^2 Ma k sin(kx)
        a_analytic = C0**2 * MA * cfg.k * np.sin(cfg.k * x)
        k_eff_over_k = np.sum(a * np.sin(cfg.k * x)) / np.sum(
            a_analytic * np.sin(cfg.k * x))
        # smooth kernel -> discrete gradient slightly weaker than analytic
        assert k_eff_over_k < 1.0
        assert abs(k_eff_over_k - 1.0) < 0.02
        # predicted wave-speed error from the modified wavenumber
        pred_err = k_eff_over_k - 1.0
        # measured error from the actual SPH run
        _, _, meas = _run(res)
        meas_err = (meas["c_measured"] - C0) / C0
        # the two agree in sign and magnitude (within 0.2 percentage points;
        # the residual is the RK2 time-integration + Lagrangian phase error)
        assert abs(pred_err - meas_err) < 0.002


def test_modified_wavenumber_consistent_with_wave_speed():
    """First-principles check: the measured wave-speed error is explained by
    the discrete SPH gradient's modified wavenumber (independent of the time
    integration).  For a smooth kernel the discrete gradient is slightly weaker
    than the analytic one (``k_eff/k < 1``), which is exactly the sign and
    magnitude of the measured ``c < c0`` error -- so the benchmark result is a
    genuine numerical-dispersion effect, not an artifact of the measurement.
    """
    from tensorsph.acoustics.wave_tube import _forces
    for res in [40, 80]:
        cfg = WaveTubeConfig(n_particles=res, L=L, rho0=RHO0, c0=C0,
                             gamma=GAMMA, Ma=MA)
        x = np.arange(res, dtype=np.float64) * cfg.dx
        rho = RHO0 + cfg.density_amplitude * np.cos(cfg.k * x)
        v = np.zeros(res)
        a, _ = _forces(x, rho, v, cfg)
        # analytic acceleration for the linearised Tait EOS:
        #   p' = rho0 c0^2 (drho/rho0),  a = -(1/rho0) dp'/dx = c0^2 Ma k sin(kx)
        a_analytic = C0**2 * MA * cfg.k * np.sin(cfg.k * x)
        k_eff_over_k = np.sum(a * np.sin(cfg.k * x)) / np.sum(
            a_analytic * np.sin(cfg.k * x))
        # smooth kernel -> discrete gradient slightly weaker than analytic
        assert k_eff_over_k < 1.0
        assert abs(k_eff_over_k - 1.0) < 0.02
        # predicted wave-speed error from the modified wavenumber
        pred_err = k_eff_over_k - 1.0
        # measured error from the actual SPH run
        _, _, meas = _run(res)
        meas_err = (meas["c_measured"] - C0) / C0
        # the two agree in sign and magnitude (within 0.2 percentage points;
        # the residual is the RK2 time-integration + Lagrangian phase error)
        assert abs(pred_err - meas_err) < 0.002
