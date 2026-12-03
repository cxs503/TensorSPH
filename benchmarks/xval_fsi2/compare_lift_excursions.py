"""Diagnose sustained and extreme FSI2 lift on the matched 15–25 s histories."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_reflected_spacing import compare


def excursions(t, beam, body_pressure, viscous, converged, scale, reference):
    arrays = [np.asarray(x) for x in (t, beam, body_pressure, viscous, converged)]
    if any(x.ndim != 1 or x.size != len(t) or not np.isfinite(x).all() for x in arrays):
        raise ValueError("time, loads and convergence need aligned finite samples")
    if not len(t) or not np.all(np.diff(t) > 0) or scale <= 0 or not np.isin(converged, (0, 1)).all():
        raise ValueError("need ordered samples, a positive force scale and Boolean convergence flags")
    t, beam, pressure, viscous, converged = arrays
    total = (pressure + viscous) / scale
    centre, amplitude = reference
    outside = np.abs(total - centre) > amplitude
    ok = converged.astype(bool)
    indices = {"min": int(np.argmin(total)), "max": int(np.argmax(total))}
    peaks = {}
    for label, i in indices.items():
        peaks[label] = dict(time_s=float(t[i]), total_cl=float(total[i]), beam_pressure_cl=float(beam[i]/scale),
                            cylinder_pressure_cl=float((pressure[i]-beam[i])/scale),
                            viscous_cl=float(viscous[i]/scale), coupling_converged=bool(ok[i]))
    lo, hi = np.quantile(total, (.025, .975), method="linear")
    return dict(samples=len(t), unconverged_samples=int((~ok).sum()), outside_samples=int(outside.sum()),
                converged_outside_samples=int((outside & ok).sum()), full_half_range_cl=float(np.ptp(total)/2),
                converged_half_range_cl=float(np.ptp(total[ok])/2) if ok.any() else None,
                central_95_half_range_cl=float((hi-lo)/2), extrema=peaks)


def measure(directory):
    source = json.loads((Path(__file__).parent/"reference/canonical/sources.json").read_bytes())
    ref = [q / 50. for q in source["source_lift_mean_and_half_range_N_m"]]
    rows = []
    for half in (False, True):
        prefix = "reflected-half-clamp" if half else "reflected-outlet"
        paired = compare(directory, 25, half_cell_clamp=half)
        for meta in paired["runs"]:
            dx = meta["dx_m"]
            name = f"{prefix}-dx{round(100*dx):03d}-25s.npz"
            with np.load(directory/name, allow_pickle=False) as h:
                mask = h["t"] >= 15.
                row = excursions(*(h[k][mask] for k in ("t", "lift", "body_lift_fit", "lift_viscous",
                                                         "coupling_converged")),
                                 meta["body_force"]["scale_0.5_rho_U2_D"], ref)
            if row["samples"] != meta["window"]["n_samples"] or row["unconverged_samples"] != meta["coupling"]["unconverged_steps"]:
                raise ValueError("force and coupling windows differ")
            np.testing.assert_allclose(row["full_half_range_cl"],meta["body_force"]["cl_amplitude"],rtol=1e-13)
            rows.append(dict(half_cell_clamp=half, dx_m=dx, tip_window_status=meta["tip_gate"]["status"], **row))
    return dict(physical_window_s=[15,25], reference_mean_cl=ref[0], reference_half_range_cl=ref[1],
                source=source["sources"]["published_table"], runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.assets)
    if args.check_against and result != json.loads(args.check_against.read_text()):
        raise ValueError("lift records differ")
    print(json.dumps(result, indent=2, allow_nan=False))
