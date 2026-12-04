"""Compare both native cylinder-pressure arms on the identical developed fluid states."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorsph.fsi2_modal import transverse_tip_projection
from tensorsph.fsi2_strong_coupling import run_fsi2_strong
from verify_fsi2_tip_developed_window import developed_state


def measure(archive):
    case,state = developed_state(archive, False)
    _,weights = transverse_tip_projection(case)
    _,run = run_fsi2_strong(case,240,state=state,interface_solver="aitken",max_iter=6,tol=.001,
                            tip_mode_weights=weights, record_cylinder_pressure=True)
    history = run["history"]
    if case.cylinder_load_arm != "fit" or run["aborted"] or run["n_steps"] != 240:
        raise ValueError("expected 240 accepted steps with both cylinder-pressure observers")
    with np.load(archive/"exposed-tip-developed-sides.npz",allow_pickle=False) as original:
        for key in original:
            np.testing.assert_array_equal(original[key][:240],history[key],err_msg=key)
    scale = .5*case.rho0*case.inlet_u_mean()**2*case.cylinder_d
    result = dict(interval_s=[history["t"][0],history["t"][-1]],scale_N_per_m=scale,
                  minimum_coverage=min(history["cyl_coverage"]),observations=240)
    for direction in ("drag","lift"):
        beam = np.asarray(history[direction])
        fitted = np.asarray(history["cyl_"+direction+"_fit"])
        averaged = np.asarray(history["cyl_"+direction])
        viscous = np.asarray(history[direction+"_viscous"])
        np.testing.assert_array_equal(fitted+beam,history["body_"+direction+"_fit"])
        values={}
        for name,pressure in (("kernel_average",averaged),("linear_fit",fitted)):
            body=(pressure+beam+viscous)/scale
            values[name]=dict(cylinder_mean_N_per_m=float(pressure.mean()),
                              cylinder_half_range_N_per_m=float(np.ptp(pressure)/2),
                              body_mean_coefficient=float(body.mean()),body_half_range_coefficient=float(np.ptp(body)/2))
        values["rms_cylinder_difference_N_per_m"]=float(np.sqrt(np.mean((fitted-averaged)**2)))
        result[direction]=values
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(measure(p.parse_args().archive),indent=2,allow_nan=False))
