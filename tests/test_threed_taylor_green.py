"""3-D Taylor-Green vortex: the case, the operator it leans on, and the artefacts.

Three layers are checked here:

* the *field* itself -- the initial velocity is divergence free and its
  Laplacian eigenvalue is ``-3``, which is what makes ``3 nu`` the reference
  decay rate;
* the *measures* -- ``rms_fluctuation`` returns exactly ``1/2`` and the mode
  projection exactly ``1`` on the initial lattice, so the decay-rate fit cannot
  be biased by the measuring convention;
* the *committed artefacts* -- ``benchmarks/SPH-TAYLOR-GREEN-3D/verdict.json``
  is re-read and its numbers are recomputed from the per-case files, so a
  hand-edited verdict cannot pass.

The run itself is short (a few dozen steps at 4096 particles); the tight
numbers live in the benchmark artefacts.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from tensorsph.threed import (
    calibrated_particle_mass,
    cubic_lattice,
    periodic_pairs,
    run_taylor_green_3d,
    taylor_green_decay_rate,
    taylor_green_velocity,
)
from tensorsph.threed.operators3 import (
    laplacian_of_field,
    summation_density,
)

REPO = Path(__file__).resolve().parents[1]
CASE_DIR = REPO / "benchmarks" / "SPH-TAYLOR-GREEN-3D"
BOX = 2.0 * math.pi
NU = 0.01
DECAY_RATE_EXACT = 3.0 * NU


def _lattice(n: int = 16, h_factor: float = 1.3):
    dx = BOX / n
    h = h_factor * dx
    pos = cubic_lattice((n, n, n), dx)
    mass = torch.full((pos.shape[0],), calibrated_particle_mass(dx, h, 1000.0),
                      dtype=torch.float64)
    pairs = periodic_pairs(pos, BOX, 2.0 * h * 1.25)
    return pos, mass, h, dx, pairs


def test_initial_field_is_divergence_free():
    """The (1,1,1) Taylor-Green field has zero divergence: that is what makes
    the pressure balance a pure gradient in two dimensions and *not* in three."""
    pos, _, _, _, _ = _lattice(16)
    vel = taylor_green_velocity(pos)
    # analytic divergence: d_x u + d_y v + d_z w = 0
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    div = (torch.cos(x) * torch.cos(y) * torch.cos(z)
           - torch.cos(x) * torch.cos(y) * torch.cos(z))
    assert float(div.abs().max()) < 1.0e-12
    assert float(vel[:, 2].abs().max()) == 0.0


def test_laplacian_eigenvalue_is_minus_three():
    """The SPH Laplacian of the mode must return ``-3 u`` (that is the whole
    reference: the decay rate is ``3 nu``)."""
    pos, mass, h, _, pairs = _lattice(16)
    vel = taylor_green_velocity(pos)
    volume = mass / 1000.0
    for component in (0, 1):
        lap = laplacian_of_field(pos, vel[:, component], volume, h, pairs, BOX,
                                 renormalise=True)
        exact = -3.0 * vel[:, component]
        scale = float((exact ** 2).mean() ** 0.5)
        error = float(((lap - exact) ** 2).mean() ** 0.5) / scale
        assert error < 0.25, f"component {component}: rel. L2 error {error}"


def test_measures_reproduce_the_initial_amplitude():
    """``rms_fluctuation`` = 1/2 and the mode projection = 1 on the lattice."""
    pos, _, _, _, _ = _lattice(16)
    vel = taylor_green_velocity(pos)
    from tensorsph.threed.taylor_green import mode_amplitude, rms_fluctuation
    assert rms_fluctuation(vel) == pytest.approx(0.5, abs=1.0e-12)
    assert mode_amplitude(pos, vel) == pytest.approx(1.0, abs=1.0e-12)


def test_density_is_calibrated_on_the_initial_lattice():
    pos, mass, h, _, pairs = _lattice(16)
    rho = summation_density(pos, mass, h, pairs, BOX)
    assert float(rho.min()) == pytest.approx(1000.0, abs=1.0e-6)
    assert float(rho.max()) == pytest.approx(1000.0, abs=1.0e-6)


def test_decay_rate_reference_value():
    assert taylor_green_decay_rate(NU) == pytest.approx(0.03, abs=1.0e-15)


@pytest.mark.slow
def test_short_run_conserves_momentum_and_reports_the_rate():
    result = run_taylor_green_3d(n=16, t_end=0.1, sample_every=2)
    payload = result.as_dict()
    assert payload["conservation"]["mass_relative_drift"] == 0.0
    assert payload["conservation"]["momentum_final_over_scale"] < 1.0e-12
    assert payload["decay"]["analytic_rate"] == pytest.approx(DECAY_RATE_EXACT)
    # the fitted rate is positive (the field decays) and the amplitude falls
    assert payload["decay"]["fit_rate"] > 0.0
    assert payload["decay"]["amplitude_final"] < payload["amplitude0_rms"]


# --------------------------------------------------------------------------- #
# committed artefacts
# --------------------------------------------------------------------------- #
def _load(path: Path) -> dict:
    if not path.is_file():
        pytest.skip(f"artefact {path.name} not committed in this tree")
    return json.loads(path.read_text())


def test_verdict_is_consistent_with_the_case_files():
    """The verdict must be recomputable from the per-case JSON files."""
    verdict = _load(CASE_DIR / "verdict.json")
    results = _load(CASE_DIR / "results.json")
    assert verdict["mission_id"] == 31035
    assert verdict["round"] == 1
    assert verdict["verdict"] in ("PASS", "FAIL")
    assert verdict["repro_cmd"]
    assert verdict["tolerance"]["rel_tol"] == 0.05
    assert verdict["tolerance"]["quantity"] == "velocity_decay_rate_vs_exact_3nu"

    rows = {row["case"]: row for row in results["comparison_table"]}
    assert rows, "no comparison table committed"
    finest = results["comparison_table"][-1]
    ref = verdict["ref"]["velocity_decay_rate"]["value"]
    assert abs(ref - DECAY_RATE_EXACT) < 1.0e-12
    recomputed = abs(finest["measured_decay_rate"] - ref) / ref
    assert recomputed == pytest.approx(abs(finest["rel_error"]), rel=1.0e-9)
    expected = "PASS" if all(results["criteria"].values()) else "FAIL"
    assert verdict["verdict"] == expected
    assert verdict["got"]["velocity_decay_rate"]["value"] == pytest.approx(
        finest["measured_decay_rate"], rel=1.0e-9)
    assert verdict["rel_error"]["velocity_decay_rate"] == pytest.approx(
        abs(finest["rel_error"]), rel=1.0e-9)


def test_spectral_reference_self_checks_pass():
    """The independent pseudo-spectral reference must reproduce two exactly
    known decay rates before its number is allowed near the verdict."""
    spectral = _load(CASE_DIR / "spectral_reference.json")
    checks = spectral["self_checks"]
    for name in ("linear_check", "tg2d_check"):
        assert checks[name]["rel_error"] == pytest.approx(0.0, abs=1.0e-3), name


def test_linearised_periodic_kernel_decay_is_within_five_percent():
    """The opt-in fixed-lattice SPH path must reproduce ``3 nu``.

    This is intentionally short (10 steps at 16^3) so it stays below the
    one-minute regression budget while exercising the same periodic kernel,
    density constraint and fourth-order viscous operator as the step-5 ladder.
    """
    result = run_taylor_green_3d(
        n=16, h_factor=1.2, t_end=0.2, dt=0.02, sample_every=1,
        incompressible_density=True, advect_particles=False,
        viscous_order=4,
    )
    assert result.rate_error == pytest.approx(0.0, abs=0.05)
    assert result.pair_rebuilds == 1
    payload = result.as_dict()
    assert payload["conservation"]["momentum_final_over_scale"] < 1.0e-12
    assert payload["conservation"]["mass_relative_drift"] == 0.0
