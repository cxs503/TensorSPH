"""Localize FSI2 beam pressure lift at synchronized whole-body extrema."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import tensorsph.fsi2_strong_coupling as coupling
from verify_developed_beam_pressure import measure as replay


def measure(snapshot, reference):
    original = coupling._fluid_load
    stations = {False: {}, True: {}}

    def record(state, case, *args, **kwargs):
        result = original(state, case, *args, **kwargs)
        upper, lower = result["f_beam"][:, 1].detach().numpy().copy().reshape(2, -1)
        # Aitken may evaluate the same time step repeatedly. The accepted load
        # is the last evaluation, as checked against every archived beam lift.
        stations[case.fluid_side_beam_pressure][state.time] = upper + lower
        return result

    with patch.object(coupling, "_fluid_load", record):
        result = replay(snapshot)
    if result != json.loads(reference.read_bytes()):
        raise ValueError("developed restart differs from the archived two-branch response")
    rows = []
    for branch in result["runs"]:
        sided = branch["fluid_side_only"]
        channels = branch["channels"]
        loads = np.stack(list(stations[sided].values()))
        n = loads.shape[1]
        beam = np.array(channels["lift"])
        np.testing.assert_allclose(loads.sum(axis=1), beam, atol=1.e-11)
        total = np.array(channels["body_lift_fit"]) + channels["lift_viscous"]
        low, high = int(total.argmin()), int(total.argmax())
        # Half the force difference divided by the dynamic force scale of 2 N/m.
        contributions = (loads[high] - loads[low]) / 4.
        cylinder = np.array(channels["body_lift_fit"]) - beam
        viscous = np.array(channels["lift_viscous"])
        cyl, visc = [(c[high]-c[low])/4. for c in (cylinder, viscous)]
        amplitude = (total[high]-total[low])/4.
        np.testing.assert_allclose(contributions.sum()+cyl+visc, amplitude, rtol=1.e-13)
        coord = np.linspace(0., 1., n)
        edges = np.searchsorted(coord, [1./3., 2./3.])
        thirds = [float(region.sum()) for region in np.split(contributions, edges)]
        rows.append(dict(fluid_side_only=sided, stations_per_face=n,
                         minimum_time_s=channels["t"][low], maximum_time_s=channels["t"][high],
                         whole_body_half_range_cl=float(amplitude), beam_thirds_cl=thirds,
                         cylinder_pressure_cl=float(cyl), viscous_cl=float(visc),
                         stations=[[float(s),float(p)] for s,p in zip(coord,contributions,strict=True)]))
    return dict(start_s=result["start_s"],end_s=result["end_s"],steps=result["steps"],runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    report = measure(args.snapshot, args.reference)
    if args.check_against and report != json.loads(args.check_against.read_bytes()):
        raise ValueError("spanwise pressure lift differs from archive")
    print(json.dumps(report, indent=2, allow_nan=False))
