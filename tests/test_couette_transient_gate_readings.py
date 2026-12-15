import pytest

from benchmarks.couette_transient.run import gate_run, verdict


@pytest.mark.parametrize("field", ["flux_rel", "shear_rel", "t_star"])
def test_nonfinite_reading_fails(field):
    sample = dict(t_star=0.1, l2_rel=0.0, flux_rel=0.0, shear_rel=0.0)
    assert gate_run({"max_mach": 0.01}, {"0.1": sample}, "finite")["status"] == "PASS"
    sample[field] = float("nan")
    assert gate_run({"max_mach": 0.01}, {"0.1": sample}, "invalid")["status"] == "FAIL"


def test_no_gated_samples_fails():
    result = gate_run({"max_mach": 0.01}, {"0.05": {"t_star": 0.05}}, "early")
    assert result["status"] == "FAIL"
    assert result["n_gated_samples"] == 0


def test_nonfinite_control_flux_fails():
    run = dict(resolution=16, wall_friction=1, sound_speed=20, dt_factor=0.3,
               gate={"status": "PASS"})
    control = {"metrics": {"0.5": {"t_star": 0.5, "flux_rel": -1.0}}}
    assert verdict([run], control)["status"] == "PASS"
    control["metrics"]["0.5"]["flux_rel"] = float("nan")
    assert verdict([run], control)["status"] == "FAIL"


def test_empty_convergence_window_and_missing_control_are_reported():
    run = dict(label="late", resolution=16, wall_friction=1, sound_speed=20,
               dt_factor=0.3, gate={"status": "PASS"},
               metrics={"0.5": {"t_star": 0.5, "l2_rel": 0.0}})
    control = {"metrics": {"0.5": {"missing": True}}}
    result = verdict([run, dict(run, resolution=32)], control)
    assert result["status"] == "FAIL"
    assert "late: no samples in the convergence window" in result["reasons"]
    assert "free-slip control has no finite sample time" in result["reasons"]
