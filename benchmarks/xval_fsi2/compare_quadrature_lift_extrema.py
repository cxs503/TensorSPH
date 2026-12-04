"""Partition the measured FSI2 lift half-range at synchronized total-force extrema."""
import argparse
import json
from pathlib import Path

import numpy as np

from verify_pressure_window import MODES, measure


def partition(time, beam, pressure, viscous, scale):
    """Return signed half-differences at the first whole-body minimum and maximum."""
    parts = np.stack((beam, pressure - beam, viscous)) / scale
    total = (pressure + viscous) / scale
    if not len(total) or not np.isfinite(parts).all():
        raise ValueError("expected finite force histories")
    low, high = int(total.argmin()), int(total.argmax())
    signed = (parts[:, high] - parts[:, low]) / 2
    amplitude = float((total[high] - total[low]) / 2)
    np.testing.assert_allclose(signed.sum(), amplitude, rtol=1e-13, atol=1e-13)
    return dict(minimum_s=float(time[low]), maximum_s=float(time[high]),
                amplitude_cl=amplitude, beam_pressure_cl=float(signed[0]),
                cylinder_pressure_cl=float(signed[1]), viscous_cl=float(signed[2]))


def study(assets):
    sources = json.loads((Path(__file__).parent / "reference/canonical/sources.json").read_bytes())
    reference = sources["source_lift_mean_and_half_range_N_m"][1] / 50.
    rows = []
    uniform = "similarity_corrected_fluid-side-mean-dx002"
    for end in (25, 35, 45):
        directory = assets if end == 25 else assets / f"fluid-side-quadrature-{end}s"
        for trapezoid in (False, True):
            name = uniform.replace("-dx", "-trapezoid-dx") if trapezoid else uniform
            base = directory / name
            run = measure(base, MODES[uniform], trapezoidal=trapezoid, start=end-10, end=end)
            if run["aborted"]:
                raise ValueError(f"incomplete trajectory: {base}")
            force = run["force"]
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as history:
                mask = history["t"] >= end - 10
                data = [history[k][mask] for k in ("t", "lift", "body_lift_fit", "lift_viscous")]
            result = partition(*data, force["scale_0.5_rho_U2_D"])
            np.testing.assert_allclose(result["amplitude_cl"], force["cl_amplitude"], rtol=1e-13)
            rows.append(dict(window_s=[end-10, end], quadrature="trapezoidal" if trapezoid else "uniform",
                             tip_gate=run["score"], relative_amplitude_error=(result["amplitude_cl"]-reference)/reference,
                             **result))
    return dict(reference_half_range_cl=reference, published_table=sources["sources"]["published_table"], runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    report = study(args.assets)
    if args.check_against and report != json.loads(args.check_against.read_bytes()):
        raise ValueError("lift half-range partition differs from the archive")
    print(json.dumps(report, indent=2, allow_nan=False))
