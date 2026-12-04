"""Attribute whole-body lift fluctuations on the matched FSI2 pressure histories."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_lift_excursions import excursions
from verify_pressure_window import MODES, measure as verify_run


def variance_budget(beam, cylinder, viscous):
    """Return signed population covariances of each coefficient with the total."""
    parts = np.stack((beam, cylinder, viscous))
    if parts.ndim != 2 or not parts.shape[1] or not np.isfinite(parts).all():
        raise ValueError("expected three finite nonempty coefficient histories")
    centred = parts - parts.mean(axis=1, keepdims=True)
    total = centred.sum(axis=0)
    variance = float(np.mean(total**2))
    covariances = np.mean(centred * total, axis=1)
    np.testing.assert_allclose(covariances.sum(), variance, rtol=1e-12, atol=1e-14)
    return dict(total_variance_cl2=variance,
                covariance_cl2=dict(zip(("beam_pressure", "cylinder_pressure", "viscous"),
                                        map(float, covariances), strict=True)))


def measure(directory):
    source = json.loads((Path(__file__).parent/"reference/canonical/sources.json").read_bytes())
    reference = [x / 50. for x in source["source_lift_mean_and_half_range_N_m"]]
    rows = {}
    for name, mode in MODES.items():
        base = directory/name
        run = verify_run(base, mode)
        if run["aborted"]:
            raise ValueError("the component comparison requires three complete physical windows")
        force_scale = run["force"]["scale_0.5_rho_U2_D"]
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as history:
            mask = history["t"] >= 15.
            t, beam, pressure, viscous, converged = [
                history[k][mask] for k in ("t", "lift", "body_lift_fit", "lift_viscous", "coupling_converged")]
        row = excursions(t, beam, pressure, viscous, converged, force_scale, reference)
        np.testing.assert_allclose(row["full_half_range_cl"], run["force"]["cl_amplitude"], rtol=1e-13)
        budget = variance_budget(beam/force_scale, (pressure-beam)/force_scale, viscous/force_scale)
        rows[name] = dict(tip_window_status=run["score"], **row, **budget)
    return dict(physical_window_s=[15,25], reference_mean_cl=reference[0],
                reference_half_range_cl=reference[1], source=source["sources"]["published_table"], runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.assets)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("pressure lift components differ")
    print(json.dumps(result, indent=2, allow_nan=False))
