"""Tests for the similarity-corrected FSI2 coupled driver.

Anchor: ``XVAL-SPH-FSI2-BENCHMARK-AND-FORCE-FROM-FLUID``.

What is asserted (invariants, not just execution)
-------------------------------------------------
* the beam first-bending frequency helper reproduces an independently typed
  closed form (``1.8751^2/(2 pi) sqrt(EI/rhoA L^4)``) -- the number that fixes
  the measurement window;
* ``window_stats`` really is a half-range over ``t >= t_start`` (checked on a
  synthetic series with a known answer, including the ``t_start`` cut);
* ``dominant_frequency`` recovers an injected sine frequency;
* the checkpoint round-trip is exact (bitwise on the beam nodes, and it carries
  ``state.time``) so a long run can be chained across queue jobs;
* a 12-step coupled run at the coarsest usable resolution is finite, advances
  ``state.time`` by exactly ``n * dt`` and stays on the similarity point.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "xval_fsi2"))

import run_similarity_corrected as drv  # noqa: E402
from tensorsph.fsi2_similarity import similarity_report  # noqa: E402
from tensorsph.fsi2_turek_hron import initial_state  # noqa: E402
from tensorsph.fsi2_strong_coupling import run_fsi2_strong  # noqa: E402


def test_beam_first_frequency_matches_closed_form():
    case = drv.build_case(dx=0.02, u_mean=0.2, c0=5.0, ratio=10.0)
    got = drv.beam_first_frequency(case)
    t, L = case.beam_thickness, case.beam_length
    ei = case.beam_E * t ** 3 / 12.0
    rho_a = case.beam_rho * t
    want = 1.8751 ** 2 / (2.0 * math.pi) * math.sqrt(ei / (rho_a * L ** 4))
    assert got == pytest.approx(want, rel=1e-12)
    assert 1.0 / got == pytest.approx(16.02, rel=.001)


def test_window_stats_half_range_and_start_cut():
    t = np.arange(0.0, 1.0, 0.01)
    series = {"t": t.tolist(),
              "tip_x": np.zeros_like(t).tolist(),
              "tip_y": np.sin(2 * np.pi * t).tolist()}
    full = drv.window_stats(series, 0.0)
    assert full["tip_y_amplitude"] == pytest.approx(1.0, abs=0.02)
    assert full["tip_y_mean"] == pytest.approx(0.0, abs=0.02)
    # cutting at t = 0.25 keeps only samples at or after the crest: the
    # half-range of a *partial* sine window is not the full amplitude, so only
    # the raw min/max and the sample count are asserted here
    cut = drv.window_stats(series, 0.25)
    assert cut["n_samples"] == 75
    assert cut["tip_y_max"] == pytest.approx(1.0, abs=0.02)
    assert cut["tip_y_min"] == pytest.approx(-1.0, abs=0.02)
    # an all-zero series has zero amplitude, not NaN
    zeros = {"t": t.tolist(), "tip_x": np.zeros_like(t).tolist(),
             "tip_y": np.zeros_like(t).tolist()}
    assert drv.window_stats(zeros, 0.0)["tip_y_amplitude"] == 0.0


def test_dominant_frequency_recovers_injected_sine():
    dt = 0.01
    t = np.arange(0.0, 20.0, dt)
    f0 = 0.4
    y = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.05
    assert drv.dominant_frequency(t, y) == pytest.approx(f0, rel=0.05)


def test_checkpoint_round_trip_is_exact(tmp_path):
    case = drv.build_case(dx=0.05, u_mean=0.2, c0=5.0, ratio=10.0)
    state = initial_state(case)
    # perturb so the checkpoint cannot be confused with a fresh state
    state.beam_nodes = state.beam_nodes + 1.0e-4
    state.beam_vel = state.beam_vel + 2.0e-4
    state.fluid_vel = state.fluid_vel + 1.0e-5
    state.inflow_deficit_rows = torch.tensor([0.001, 0.002])
    state.inflow_deficit = 0.0015
    state.time = 0.123
    hist = {"t": [0.1, 0.123], "tip_x": [0.0, 1e-5], "tip_y": [0.0, -2e-5]}
    path = tmp_path / "ck.pt"
    meta = {"dx": 0.05, "c0": 5.0, "ratio": 1.0, "solver": "iqn-ils",
            "u_mean": 0.2}
    drv.save_checkpoint(path, state, hist, meta)

    fresh = initial_state(case)
    back, prev = drv.load_checkpoint(path, fresh)
    assert back["tip_y"] == hist["tip_y"]
    assert back["t"] == hist["t"]
    assert fresh.time == pytest.approx(0.123)
    assert torch.equal(fresh.beam_nodes, state.beam_nodes)
    assert torch.equal(fresh.beam_vel, state.beam_vel)
    assert torch.equal(fresh.fluid_vel, state.fluid_vel)
    assert torch.equal(fresh.inflow_deficit_rows, state.inflow_deficit_rows)
    assert fresh.inflow_deficit == state.inflow_deficit
    assert prev["solver"] == "iqn-ils"


def test_short_coupled_run_is_finite_and_advances_time():
    """A 12-step run at the coarsest usable dx: finite, on the similarity point."""
    case = drv.build_case(dx=0.05, u_mean=0.2, c0=5.0, ratio=10.0)
    assert similarity_report(case)["passed"] is True
    state = initial_state(case)
    dt = case.dt()
    t_before = state.time
    state, res = run_fsi2_strong(case, 12, interface_solver="iqn-ils",
                                 max_iter=6, tol=1e-3, state=state,
                                 stop_on_abort=True)
    assert res["aborted"] is False
    assert res["n_steps"] == 12
    h = res["history"]
    assert np.max(np.abs(h["raw_nodal_work_J_m"])) > 0.
    np.testing.assert_allclose(h["face_virtual_work_J_m"], h["raw_nodal_work_J_m"],
                               rtol=1e-12, atol=1e-18)
    assert h["applied_nodal_work_J_m"] == h["raw_nodal_work_J_m"]
    assert state.time == pytest.approx(t_before + 12 * dt, rel=1e-12)
    tip = np.asarray(res["history"]["tip_y"], dtype=float)
    assert tip.size == 12
    assert np.all(np.isfinite(tip))
    # the beam cannot move more than its own length in 12 steps
    assert np.abs(tip).max() < case.beam_length

@pytest.mark.parametrize("affine", [False, True])
def test_resumed_driver_matches_continuous_history_at_absolute_end(tmp_path, monkeypatch, affine):
    dt = drv.build_case(0.05, 0.2, 5.0, 1.0).dt()
    checkpoint = tmp_path / "split.pt"
    def run(tag, steps, *extra, affine_fit=affine):
        pressure_flags = ["--fluid-side-beam-pressure"] if affine else []
        if affine_fit:
            pressure_flags.append("--affine-beam-pressure")
        monkeypatch.setattr(sys, "argv", [
            "fsi2", "--dx", "0.05", "--t-end", str(steps * dt),
            "--ckpt-every", "2", "--solver", "aitken", "--max-iter", "3",
            "--tag", tag, "--out-dir", str(tmp_path), *pressure_flags, *extra])
        assert drv.main() == 0

    run("direct.24", 24, "--ckpt-every", "24", "--beam-modes")
    run("split", 13, "--ckpt", str(checkpoint))
    run("split", 24, "--ckpt", str(checkpoint), "--resume", "--beam-modes")
    with np.load(tmp_path / "similarity_corrected_direct.24.npz") as direct, np.load(
        tmp_path / "similarity_corrected_split.npz"
    ) as split:
        assert len(split["t"]) == 24
        assert split["t"][-1] == pytest.approx(24 * dt)
        for key in direct.files:
            if key.startswith(("tip_y_mode_", "transverse_")) or key == "axial_load_work_J_m":
                assert np.isnan(split[key][:13]).all()
                np.testing.assert_array_equal(split[key][13:], direct[key][13:])
            else:
                np.testing.assert_array_equal(split[key], direct[key])
    with pytest.raises(SystemExit, match="affine_beam_pressure"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", affine_fit=not affine)
    with pytest.raises(SystemExit, match="fluid_wall_friction"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--fluid-wall-friction", "1")
    with pytest.raises(SystemExit, match="lattice_beam_support"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--lattice-beam-support")
    with pytest.raises(SystemExit, match="lattice_cylinder_support"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--lattice-cylinder-support")
    with pytest.raises(SystemExit, match="reflected_outlet"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--reflected-outlet")
    with pytest.raises(SystemExit, match="iterate_wall_velocity"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--iterate-wall-velocity")
    with pytest.raises(SystemExit, match="ramp_time"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--ramp-time", "1")
    with pytest.raises(SystemExit, match="ae"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--ae", "5600")
    with pytest.raises(SystemExit, match="max_iter"):
        run("split", 25, "--ckpt", str(checkpoint), "--resume", "--max-iter", "6")



def test_tip_scoring_requires_similar_physics_and_stationary_cycles():
    case = drv.build_case(0.05, 0.2, 5., 10.)
    sim = similarity_report(case)
    t = np.arange(0., 25., 0.05)
    y = np.sin(2 * np.pi * t / 2.5)
    hist = {"t": t, "tip_y": 0.0806 * y, "tip_x": 0.01244 * y,
            "max_speed": np.ones_like(t)}
    stats = drv.window_stats(hist, 0.)
    result = drv.tip_comparison(hist, stats, case, sim, False)
    assert result["passed_3"] and result["status"] == "scored"
    assert result["periodicity"]["period_s"] == pytest.approx(2.5, abs=0.05)
    clearance = np.full_like(t, .1)
    for value, reason in ((-.001, "beam surface left the channel during integration"),
                          (np.nan, "beam surface clearance has incomplete coverage")):
        upper = clearance.copy()
        upper[1] = value
        face_hist = dict(hist, beam_bottom_clearance_m=clearance, beam_top_clearance_m=upper)
        rejected = drv.tip_comparison(face_hist, stats, case, sim, False)
        assert rejected["status"] == "withheld" and reason in rejected["reasons"]
        assert rejected["first_tip_wall_exit"] is None
    for verdict in (
        drv.tip_comparison(hist, drv.window_stats(hist, 22.), case, sim, False),
        drv.tip_comparison(hist, stats, case, {"passed": False}, False),
        drv.tip_comparison(hist, stats, case, sim, True),
        drv.tip_comparison({**hist, "max_speed": 6 * hist["max_speed"]}, stats, case, sim, False),
    ):
        assert verdict["status"] == "withheld"
        assert verdict["rows"] == []


@pytest.mark.parametrize("height,wall", [(-.001, "bottom"), (.411, "top")])
def test_tip_exit_before_stationary_window_invalidates_score(height, wall):
    case = drv.build_case(.02, .2, 5., 10.)
    t = np.arange(0., 25., .05)
    y = .0806 * np.sin(2 * np.pi * t / 2.5)
    y[1] = height - case.cylinder_y
    hist = dict(t=t, tip_x=.01244 * np.sin(2 * np.pi * t / 2.5),
                tip_y=y, max_speed=np.ones_like(t))
    gate = drv.tip_comparison(hist, drv.window_stats(hist, 2.), case,
                              similarity_report(case), False)
    assert gate["status"] == "withheld"
    event = gate["first_tip_wall_exit"]
    assert event["time_s"] == t[1] and event["wall"] == wall
    assert event["tip_height_m"] == pytest.approx(height)
    assert gate["reasons"] == ["beam-tip centreline left the channel during integration"]


def test_body_coefficients_sum_synchronous_tractions_before_taking_ranges():
    case = drv.build_case(0.02, 0.2, 5., 1.)
    h = {"body_drag_fit": [100, 5, 1], "drag_viscous": [0, -3, 1],
         "body_lift_fit": [0, 2, -2], "lift_viscous": [0, -1, 1]}
    mask = np.array([False, True, True])
    measured = drv.whole_body_force_window(h, mask, case)
    assert measured["scale_0.5_rho_U2_D"] == pytest.approx(2.)
    assert measured["cd_mean"] == pytest.approx(1.)
    assert measured["cd_amplitude"] == 0.
    assert measured["cl_amplitude"] == pytest.approx(0.5)
    h["body_drag_fit"][1] = np.nan
    assert drv.whole_body_force_window(h, mask, case)["n_samples"] == 0


def test_interface_work_window_uses_complete_steps_and_separates_motion_and_load():
    h = {"t": [0.5, 1., 1.5, 2.], "face_virtual_work_J_m": [99, 99, 2, -1],
         "wall_traction_work_J_m": [99, 99, 1, -2], "raw_nodal_work_J_m": [99, 99, 2, -1],
         "applied_nodal_work_J_m": [99, 99, 1.5, 0.]}
    budget = drv.interface_work_window(h, 1)
    assert budget["n_steps"] == 2 and budget["start_s"] == 1.
    assert budget["max_transfer_error_J_m"] == 0.
    assert budget["wall_motion_difference_J_m"] == 2.
    assert budget["load_relaxation_difference_J_m"] == 0.5
    assert budget["absolute_step_work_difference_J_m"] == 2.5


def test_coupling_window_recovers_physical_norm_and_excludes_missing_restart_samples():
    history = dict(t=[1., 2., 3.], coupling_iterations=[2, 3, 2], coupling_converged=[1, 0, 1],
                   coupling_residual=[.1, .01, .001], coupling_residual_abs=[np.nan, .02, .001],
                   aitken_omega=[np.nan, .2, .4])
    budget = drv.coupling_window(history, 1, .35)
    assert budget["iteration_counts"] == {"2": 1, "3": 1}
    assert budget["unconverged_steps"] == 1
    assert budget["max_interface_residual_norm_m"] == pytest.approx(.007)
    assert budget["aitken_omega_range"] == [.2, .4]
    assert "max_interface_residual_norm_m" not in drv.coupling_window(history, 0, .35)


def test_modal_tip_variance_accounts_for_signed_cancellation():
    signal = np.array([-1., 1., -1., 1.])
    h = dict(t=[1., 2., 3., 4.], tip_y=signal, tip_y_mode_1_m=2*signal + 1.,
             tip_y_mode_2_m=-1.25*signal)
    measured = drv.beam_mode_window(h, 0)
    assert [measured[k]["tip_variance_fraction"] for k in ("mode_1", "mode_2", "remaining")] == [2., -1.25, .25]
    assert measured["mode_1"]["rms_fluctuation_m"] == 2.
    h["tip_y_mode_2_m"][0] = np.nan
    assert drv.beam_mode_window(h, 0)["n_samples"] == 0
    assert drv.beam_mode_window(h, 1)["n_samples"] == 3


def test_complete_bending_basis_accounts_for_all_transverse_load_work():
    from tensorsph.fsi2_modal import transverse_tip_projection

    case = drv.build_case(.05, .2, 5., 1.)
    _, weights = transverse_tip_projection(case, case.n_beam_nodes - 1)
    _, result = run_fsi2_strong(case, 12, interface_solver="aitken", max_iter=3,
                                tip_mode_weights=weights)
    h = result["history"]
    work = [h[f"transverse_mode_{i+1}_work_J_m"] for i in range(len(weights))]
    assert np.max(np.abs(h["transverse_load_work_J_m"])) > 0.
    np.testing.assert_allclose(np.sum(work, axis=0), h["transverse_load_work_J_m"], rtol=1e-12, atol=1e-22)
    np.testing.assert_allclose(np.add(h["axial_load_work_J_m"], h["transverse_load_work_J_m"]),
                               h["applied_nodal_work_J_m"], rtol=1e-12, atol=1e-22)

def test_tip_frequency_uses_complete_cycles_and_scales_axes_independently():
    # Deliberately nonuniform times. A two-tone test checks x and y separately.
    t = np.arange(0., 24., .019)
    t += .002 * np.sin(t*11.)
    case = drv.build_case(.02, .2, 5., 10.)
    y = .0806 * np.sin(2*np.pi*.4*t)
    x = .01244 * np.sin(2*np.pi*.76*t + .13)
    hist = {"t": t, "tip_x": x, "tip_y": y}
    window = drv.tip_frequency_window(hist, 0, case, {"status": "scored"})
    for axis, expected in (("tip_x", .76), ("tip_y", .4)):
        assert window[axis]["status"] == "scored"
        assert window[axis]["reference_hz"] == pytest.approx(expected)
        assert window[axis]["measured_hz"] == pytest.approx(expected, abs=3.e-6)
        assert abs(window[axis]["relative_error"]) < 1.e-5
    rejected = drv.tip_frequency_window(hist, 0, case, {"status": "withheld"})
    assert rejected["tip_x"]["relative_error"] is None
    short = drv.tip_frequency_window(hist, np.searchsorted(t, 22.), case, {"status": "scored"})
    assert short["tip_y"]["status"] == "withheld"


def test_iterate_wall_work_discrepancy_is_bounded_by_interface_residual():
    from tensorsph.fsi2_strong_coupling import step_fsi2_strong

    case = drv.build_case(.05, .2, 5., 10.)
    state = initial_state(case)
    # A moving beam exercises the viscous traction and kinematic work transfer.
    state.beam_vel[:, 1] = torch.linspace(0., .01, len(state.beam_nodes))
    assert case.coupling_relaxation == 1.
    peak_work = 0.
    for _ in range(16):
        row, stats = step_fsi2_strong(state, case, case.dt(), interface_solver="aitken",
                                     max_iter=6, wall_velocity_from_iterate=True)
        discrepancy = abs(row["face_virtual_work_J_m"] - row["wall_traction_work_J_m"])
        bound = float(torch.linalg.vector_norm(state.load)) * stats.residual_abs_rel * case.beam_length
        assert discrepancy <= bound + 1.e-15
        peak_work = max(peak_work, abs(row["wall_traction_work_J_m"]))
    assert peak_work > 1.e-12


def test_particle_count_balance_excludes_left_endpoint_and_preserves_older_histories():
    h = dict(t=[0., 1., 2., 3.], n_fluid=[9, 10, 11, 8],
             injected=[np.nan, 5, 2, 1], removed=[np.nan, 4, 1, 4])
    b = drv.particle_balance_window(h, 1)
    assert b["injected"] == 3 and b["removed"] == 5
    assert b["count_change"] == -2 and b["maximum_step_count_defect"] == 0
    h["removed"][-1] += 1
    assert drv.particle_balance_window(h, 1)["maximum_step_count_defect"] == 1
    del h["injected"]
    assert drv.particle_balance_window(h, 1)["count_change"] == -2
    assert "maximum_step_count_defect" not in drv.particle_balance_window(h, 1)


def test_canonical_history_audit_preserves_earlier_exit_and_requires_complete_trajectory():
    from audit_canonical_window import audit

    c = dict(dx=.02, u_mean=.2, c0=5., rho_s_over_rho_f=10., Ae=1400., ramp_time=10., dt=.05,
             beam_E=56000., beam_rho=10000., beam_length=.35, beam_thickness=.02,
             viscosity=.2, Re=100., u_max_inlet=.3)
    t = np.arange(1, 501)*c["dt"]
    y = .0806*np.sin(2*np.pi*t/2.5)
    y[10] = .22
    hist = dict(t=t, tip_y=y, tip_x=.01244*np.sin(2*np.pi*t/1.25),
                max_speed=np.full_like(t, .2), n_fluid=np.full_like(t, 100))
    info = dict(case=c, run=dict(aborted=False, requested_steps=len(t), t_end_requested=25.), window=dict(t_start=15.))
    summary = audit(info, hist)
    assert summary["gate"]["first_tip_wall_exit"]["time_s"] == t[10]
    assert summary["frequency"]["tip_y"]["status"] == "withheld"
    assert summary["wall_exit_intervals"]["before"]["end_s"] < t[10]
    assert summary["particle_balance"]["count_change"] == 0
    with pytest.raises(ValueError, match="complete contiguous"):
        audit(info, {**hist, "t": t[:-1]})
    with pytest.raises(ValueError, match="physical metadata for beam_E"):
        audit({**info, "case": {**c, "beam_E": 5600.}}, hist)
    with pytest.raises(ValueError, match="canonical measurement window"):
        audit({**info, "window": {"t_start": 20.}}, hist)
    with pytest.raises(ValueError, match="canonical measurement window"):
        audit({**info, "run": dict(aborted=False, requested_steps=400, t_end_requested=20.)},
              {key: values[:400] for key, values in hist.items()})
    with pytest.raises(ValueError, match="nonfinite history for tip_y"):
        audit(info, {**hist, "tip_y": np.full_like(t, np.nan)})


def test_beam_surface_crossing_with_tip_inside_and_partial_restart():
    from tensorsph.fsi2_turek_hron import beam_wall_clearances

    case = drv.build_case(.02, .2, 5., 10.)
    nodes = initial_state(case).beam_nodes.clone()
    flat = beam_wall_clearances(nodes, case)
    assert flat["beam_bottom_clearance_m"] == pytest.approx(case.cylinder_y - case.beam_thickness/2)
    nodes[:, 1] = case.channel_height - .25 * case.beam_thickness
    crossed = beam_wall_clearances(nodes, case)
    assert nodes[-1, 1] < case.channel_height
    assert crossed["beam_top_clearance_m"] == pytest.approx(-.25 * case.beam_thickness)
    rec = {"t": [1., 2., 3.]}
    rec.update({k: [np.nan, flat[k], crossed[k]] for k in flat})
    diag = drv.beam_wall_history(rec)
    assert diag["samples"] == 2 and diag["total_samples"] == 3
    assert diag["first_observed_exit"] == dict(time_s=3., wall="top",
                                              clearance_m=crossed["beam_top_clearance_m"])


@pytest.mark.parametrize("dx,sensitive_body", [(.02, "beam"), (.01, "cylinder")])
def test_resting_fluid_recovers_zero_acceleration_on_complete_lattice(dx, sensitive_body):
    from verify_startup_equilibrium import measure

    result = measure(dx)
    controls = result["frozen_wall_quadrature"]
    assert sum(region["particles"] for region in result["regions"].values()) == result["particles"]
    assert result["regions"]["interior"]["peak_m_s2"] < 1e-8
    for key in ("peak_m_s2", "rms_m_s2"):
        assert result["lattice_cylinder_solver"][key] == pytest.approx(controls["lattice_cylinder"][key], abs=1e-9)
    assert controls["lattice_both"]["peak_m_s2"] < 1e-8
    assert controls["lattice_" + sensitive_body]["peak_m_s2"] < 1e-8


@pytest.mark.parametrize("reflected", [False, True])
def test_fixed_cylinder_volume_support_in_weak_step(reflected):
    from tensorsph.fsi2_turek_hron import step_fsi2

    case = drv.build_case(.01, .2, 5., 10.)
    case.lattice_cylinder_support = True
    case.reflected_outlet = reflected
    state = initial_state(case)
    stations = state.cylinder_particles.clone()
    count = len(state.fluid_pos)
    step = step_fsi2(state, case, case.dt())
    assert step["max_speed"] < 1e-9
    assert len(state.fluid_pos) == count
    torch.testing.assert_close(stations, state.cylinder_particles)


def test_beam_volume_sites_follow_rigid_motion_and_bending_velocity():
    from tensorsph.fsi2_turek_hron import beam_volume_kinematics

    case = drv.build_case(.02, .2, 5., 10.)
    case.lattice_beam_support = True
    state = initial_state(case)
    sites, nodes = state.beam_volume_sites, state.beam_nodes
    def rotate90(points):
        return torch.stack((-points[:, 1], points[:, 0]), dim=1)
    moved = rotate90(nodes) + nodes.new_tensor([.5, .1])
    drift = nodes.new_tensor([.3, -.2])
    pos, vel = beam_volume_kinematics(sites, moved, drift+2.*rotate90(moved), case)
    torch.testing.assert_close(pos, rotate90(sites)+nodes.new_tensor([.5, .1]))
    torch.testing.assert_close(vel, drift+2.*rotate90(pos))
    bent = nodes.clone()
    bent[:, 1] += .04*torch.sin(9.*nodes[:, 0])
    velocity = torch.stack((nodes[:, 0]**2, torch.cos(6.*nodes[:, 0])), dim=1)
    _, actual = beam_volume_kinematics(sites, bent, velocity, case)
    h = 1e-6
    plus, _ = beam_volume_kinematics(sites, bent+h*velocity, velocity, case)
    minus, _ = beam_volume_kinematics(sites, bent-h*velocity, velocity, case)
    torch.testing.assert_close(actual, (plus-minus)/(2*h), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("dx", [.02, .01])
def test_two_body_volume_support_preserves_quiescent_weak_and_strong_steps(dx):
    from tensorsph.fsi2_turek_hron import step_fsi2

    case = drv.build_case(dx, .2, 5., 10.)
    case.lattice_cylinder_support = case.lattice_beam_support = True
    state = initial_state(case)
    assert step_fsi2(state, case, case.dt())["max_speed"] < 1e-9
    _, output = run_fsi2_strong(case, 1, interface_solver="aitken", max_iter=6)
    assert output["history"]["max_speed"][0] < 1e-9


@pytest.mark.parametrize("volume", [False, True])
def test_wall_pair_work_balances_one_particle_momentum_at_translating_beam(volume):
    from tensorsph.fsi2_strong_coupling import _fluid_load

    case = drv.build_case(.02, .2, 5., 10.)
    case.lattice_beam_support = case.lattice_cylinder_support = volume
    case.measure_beam_pair_work = True
    state = initial_state(case)
    # The isolated particle has no external neighbours except beam wall sites.
    pos = state.beam_nodes[-2:-1] + state.beam_nodes.new_tensor([0., .015])
    vwall = state.beam_nodes.new_tensor([0., .25])
    mass = state.fluid_mass[:1] * 4
    load = _fluid_load(state, case, case.dt(), state.beam_nodes,
                       vwall.expand_as(state.beam_nodes), pos, torch.zeros_like(pos),
                       mass, case.fluid_config())
    expected = -case.dt()*float(((mass[:, None]*load["acc"])*vwall).sum())
    assert abs(expected) > 1e-7
    assert load["beam_pair_work_J_m"] == pytest.approx(expected, rel=1e-10)


def test_split_rhs_returns_zero_wall_loads_without_particle_pairs():
    from tensorsph import droplet_impact as di

    case = drv.build_case(.02, .2, 5., 10.)
    pos = torch.tensor([[0., 0.]], dtype=torch.float64)
    far = pos + 5.
    _, _, _, loads = di.rhs(pos, torch.zeros_like(pos), pos.new_ones(1), case.fluid_config(),
                            wall=far, split=True)
    torch.testing.assert_close(loads["reaction"], torch.zeros_like(far))
    torch.testing.assert_close(loads["face_pressure"], pos.new_zeros(1))


def test_fluid_wall_viscosity_reaction_on_a_prescribed_couette_profile():
    from verify_fluid_wall_shear import measure

    data = measure(.02)
    limit = data["reference_traction_Pa"]
    rows = {(r["wall_quadrature"], r["fluid_wall_friction"]): r["traction_Pa"] for r in data["rows"]}
    for wall in ("channel", "half_cell", "linear_ghost", "fitted_ghost"):
        assert rows[wall, 0.] == pytest.approx(0., abs=1e-10)
        assert rows[wall, .5] == pytest.approx(.5*rows[wall, 1.], abs=1e-10)
    assert rows["fitted_ghost", 1.] == pytest.approx(rows["linear_ghost", 1.], abs=1e-10)
    assert rows["linear_ghost", 1.] == pytest.approx(limit, rel=1e-4)
    case = drv.build_case(.02, .2, 5., 10.)
    case.fluid_wall_friction = -1.
    with pytest.raises(ValueError, match="fluid_wall_friction"):
        case.validate()


def test_fitted_channel_shear_converges_for_poiseuille_in_translating_frame():
    from verify_fluid_wall_shear import measure

    def reaction(spacing, translation):
        result = measure(spacing, poiseuille=True, translation=translation)
        return next(row["traction_Pa"] for row in result["rows"]
                    if row["wall_quadrature"] == "fitted_ghost" and row["fluid_wall_friction"] == 1.)

    coarse = reaction(.02, .3)
    fine = reaction(.01, .3)
    assert coarse == pytest.approx(reaction(.02, 0.), abs=1e-10)
    assert 0.45 < (.8 - fine) / (.8 - coarse) < .55


@pytest.mark.parametrize("dx", [.02, .0205, .01])
def test_fitted_channel_starts_at_rest_on_both_walls(dx):
    from verify_channel_wall_rest import measure

    bottom, top = [row for row in measure(dx)["rows"] if row["fitted"]]
    assert bottom["clearance_m"] == pytest.approx(top["clearance_m"], abs=1e-14)
    assert bottom["clearance_m"] > .24 * dx
    for side in (bottom, top):
        assert side["pressure_Pa"] < .001
        assert abs(side["acceleration_y_m_s2"]) < 3e-6


def test_both_fitted_wall_reactions_in_noncommensurate_fsi2_channel():
    from verify_channel_wall_rest import measure

    pairs = measure(.02, shear=True)["shear_reactions"]
    for row in pairs:
        if row["fitted"]:
            expected = .2 * .2 / .41
            if row["profile"] == "couette":
                expected *= 1 if row["side"] == "bottom" else -1
                assert row["traction_Pa"] == pytest.approx(expected, rel=1e-4)
            else:
                assert row["traction_Pa"] == pytest.approx(4 * expected, rel=.05)


def test_fitted_channel_advances_decaying_shear_mode():
    from verify_channel_shear_decay import measure

    row = measure(.02)
    assert row["relative_velocity_l2"] < .0004
    for side in ("bottom_traction_Pa", "top_traction_Pa"):
        assert row[side] == pytest.approx(row["reference_traction_Pa"], rel=.003)


def test_beam_volume_force_transfer_matches_position_gradient_and_rigid_balances():
    from tensorsph.fsi2_turek_hron import beam_volume_kinematics, beam_volume_nodal_load

    case = drv.build_case(.01, .2, 5., 10.)
    case.lattice_beam_support = True
    state = initial_state(case)
    nodes = state.beam_nodes.clone()
    nodes[:, 1] += .03 * torch.sin(11 * nodes[:, 0])
    nodes.requires_grad_()
    sites = state.beam_volume_sites
    forces = torch.stack((torch.cos(12 * sites[:, 0]), torch.sin(17 * sites[:, 0])), dim=1)
    trial_velocity = torch.stack((nodes[:, 1]**2, nodes[:, 0]**3), dim=1)
    locations, velocities = beam_volume_kinematics(sites, nodes, trial_velocity, case)
    loads = beam_volume_nodal_load(sites, nodes, forces, case)
    gradient, = torch.autograd.grad((locations * forces).sum(), nodes)
    torch.testing.assert_close(loads, gradient, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(loads.sum(dim=0), forces.sum(dim=0))
    def moment(position, force):
        return (position[:, 0]*force[:, 1] - position[:, 1]*force[:, 0]).sum()
    torch.testing.assert_close(moment(nodes, loads), moment(locations, forces))
    torch.testing.assert_close((loads * trial_velocity).sum(), (forces * velocities).sum())


@pytest.mark.parametrize("volume", [False, True])
@pytest.mark.parametrize("strong", [False, True])
def test_pair_driven_rod_applies_fluid_reaction_on_supported_sites(volume, strong):
    from tensorsph.fsi2_turek_hron import step_fsi2
    from tensorsph.fsi2_strong_coupling import step_fsi2_strong

    case = drv.build_case(.02, .2, 5., 10.)
    case.use_beam_pair_load = True
    case.measure_beam_pair_work = True
    case.lattice_beam_support = volume
    case.fluid_wall_friction = 1.
    state = initial_state(case)
    state.fluid_vel[:, 0] = .1
    if strong:
        row, stats = step_fsi2_strong(state, case, case.dt(), interface_solver="aitken")
        assert stats.converged
        assert row["raw_nodal_work_J_m"] == pytest.approx(row["face_virtual_work_J_m"], abs=1e-15)
        assert row["wall_traction_work_J_m"] == pytest.approx(row["beam_pair_work_J_m"], abs=1e-15)
    else:
        row = step_fsi2(state, case, case.dt())
    assert abs(row["drag_struct"]) > 1e-7
    resultant = state.load.new_tensor([row["drag_struct"], row["lift_struct"]])
    torch.testing.assert_close(state.load.sum(dim=0), resultant)


@pytest.mark.parametrize("inference", [False, True])
def test_rotating_faces_transfer_the_offset_couple_under_rigid_rotation(inference):
    from verify_beam_face_couple import measure

    with torch.inference_mode(inference):
        data = measure(.02, .7)
    original, fitted = data["measurements"]
    assert abs(original["moment_N"]) < 1e-12
    assert max(abs(x) for x in fitted["resultant_N_m"]) < 1e-12
    assert fitted["moment_N"] == pytest.approx(data["reference_moment_N"], abs=1e-12)
    assert fitted["nodal_power_W_m"] == pytest.approx(data["reference_power_W_m"], abs=1e-12)
    assert fitted["face_power_W_m"] == pytest.approx(fitted["nodal_power_W_m"], abs=1e-12)


def test_rotating_faces_follow_the_deformed_surface_and_preserve_virtual_work():
    from tensorsph.fsi2_turek_hron import (
        _beam_structural_load, beam_boundary_geometry, beam_face_velocity,
    )

    case = drv.build_case(.02, .2, 5., 10.)
    case.rotating_beam_faces = True
    state = initial_state(case)
    nodes = state.beam_nodes.clone()
    nodes[:, 1] += .03 * torch.sin(11 * nodes[:, 0])
    trial = torch.stack((nodes[:, 0]**2, torch.cos(3*nodes[:, 0])), dim=1)
    pos, _, interp, _ = beam_boundary_geometry(nodes, case)
    face = beam_face_velocity(case, nodes, trial, interp)
    delta = 1e-6
    plus = beam_boundary_geometry(nodes+delta*trial, case)[0]
    minus = beam_boundary_geometry(nodes-delta*trial, case)[0]
    torch.testing.assert_close(face, (plus-minus)/(2*delta), rtol=1e-8, atol=1e-10)
    force = torch.stack((pos[:, 0]**2, torch.sin(7*pos[:, 1])), dim=1)
    nodal = _beam_structural_load(case, state, nodes, interp, force)
    torch.testing.assert_close((nodal*trial).sum(), (force*face).sum())
