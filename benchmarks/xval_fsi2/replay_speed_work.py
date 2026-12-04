"""Resolve the accepted velocity update at the fastest fluid particle in FSI2."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from run_similarity_corrected import build_case, initial_state, load_checkpoint, run_fsi2_strong
from tensorsph import fsi2_strong_coupling as strong
from tensorsph.fsi2_modal import transverse_tip_projection


def replay(checkpoint, assets):
    stem = "reflected-half-clamp-dx001"
    controls = json.loads((assets / f"{stem}-controls.json").read_bytes())
    case = build_case(*(controls[k] for k in ("dx", "u_mean", "c0", "ratio", "ae", "ramp_time")))
    case.half_cell_clamp = case.reflected_outlet = True
    state = initial_state(case)
    hist, meta = load_checkpoint(checkpoint, state)
    if meta != controls:
        raise ValueError("checkpoint uses different case controls")
    with np.load(assets / f"{stem}-35s.npz") as data:
        reference = {k: data[k] for k in hist}
    samples = json.loads((assets / "reflected-half-clamp-fast-particles.json").read_bytes())["rows"]
    start = int(np.searchsorted(reference["t"], samples[0]["time_s"]))
    cursor = len(hist["t"])
    if cursor > start or cursor == 0 or state.time != hist["t"][-1]:
        raise ValueError("expected a trajectory checkpoint before the excursion")
    for k, values in hist.items():
        np.testing.assert_array_equal(reference[k][:cursor], values)
    _, weights = transverse_tip_projection(case)
    dt = case.dt()

    def advance(count):
        nonlocal state, cursor
        state, chunk = run_fsi2_strong(case, count, interface_solver=meta["solver"],
                                       max_iter=meta["max_iter"], tol=meta["tol"], state=state,
                                       stop_on_abort=True, tip_mode_weights=weights)
        if chunk["n_steps"] != count:
            raise ValueError("incomplete replay")
        for k, values in chunk["history"].items():
            np.testing.assert_array_equal(values, reference[k][cursor:cursor+count])
        cursor += count

    while cursor < start:
        advance(min(200, start-cursor))
    actual_rhs = strong._fluid_rhs
    last = None

    def observe_rhs(*args, **kwargs):
        nonlocal last
        result = actual_rhs(*args, **kwargs)
        last = (args, result)
        return result

    rows = []
    for sample in samples:
        last = None
        with patch.object(strong, "_fluid_rhs", observe_rhs):
            advance(1)
        args, (rho, pressure, acceleration) = last
        case_arg, pos, vel, mass, cfg, *rest = args
        if cfg.gravity != 0 or cfg.surface_tension_coefficient != 0:
            raise ValueError("the pressure-only evaluation requires zero gravity and surface tension")
        # Keep masses, positions, pressure boundary data and moving wall velocities fixed.
        rho_p, p, pressure_acc = actual_rhs(case_arg, pos, vel, mass, replace(cfg, viscosity=0.), *rest)
        torch.testing.assert_close(rho, rho_p, rtol=0, atol=0)
        torch.testing.assert_close(pressure, p, rtol=0, atol=0)
        i = int(torch.argmax(state.fluid_vel.norm(dim=1)))
        v0, v1 = vel[i], state.fluid_vel[i]
        torch.testing.assert_close(v0+dt*acceleration[i], v1, rtol=0, atol=0)
        assert state.time == sample["time_s"]
        np.testing.assert_array_equal(sample["position_m"], state.fluid_pos[i].tolist())
        np.testing.assert_array_equal(sample["velocity_m_s"], v1.tolist())
        pressure_dv = dt * pressure_acc[i]
        viscous_dv = dt * (acceleration[i] - pressure_acc[i])
        mean_v = (v0+v1)/2
        pressure_work = float(mean_v @ pressure_dv)
        viscous_work = float(mean_v @ viscous_dv)
        energy_change = float((v1 @ v1-v0 @ v0)/2)
        residual = energy_change-pressure_work-viscous_work
        if abs(residual) > 1e-12:
            raise ArithmeticError("specific kinetic energy change differs from the force work")
        rows.append(dict(time_s=state.time, position_m=sample["position_m"],
                         speed_m_s=sample["speed_m_s"], previous_velocity_m_s=v0.tolist(),
                         pressure_increment_m_s=pressure_dv.tolist(), viscous_increment_m_s=viscous_dv.tolist(),
                         pressure_work_J_kg=pressure_work, viscous_work_J_kg=viscous_work,
                         energy_change_J_kg=energy_change, residual_J_kg=residual))
    return dict(dt_s=dt, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = replay(args.checkpoint, args.assets)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("particle work differs from the archived replay")
    print(json.dumps(result, indent=2, allow_nan=False))
