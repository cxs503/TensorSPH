"""Reconstruct the first developed FSI2 beam pressure stencil independently."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from run_similarity_corrected import STATE_FIELDS, build_case, initial_state
import tensorsph.fsi2_strong_coupling as coupling


def pressure_stations(pos, pressure, wall, normals, h, observed, amplification_limit=None):
    rows = []
    for i, (station, normal) in enumerate(zip(wall, normals)):
        delta = pos - station
        q = np.linalg.norm(delta, axis=1)/h
        keep = (q < 2.) & (q*h > 1.e-12) & (delta @ normal > 0.)
        q = q[keep]
        values = pressure[keep]
        if not len(q):
            np.testing.assert_allclose(observed[i], 0., atol=0.)
            rows.append(dict(index=i, neighbours=0, affine_pa=0., support='empty'))
            continue
        weights = np.where(q < 1., 1.-1.5*q**2+.75*q**3, .25*(2.-q)**3)
        weights /= weights.sum()
        coords = delta[keep]/h
        centred = coords - weights @ coords
        cov = (centred.T * weights) @ centred
        rank_two = np.linalg.det(cov) > np.sqrt(np.finfo(float).eps)*np.trace(cov)**2
        # Solve for the wall interpolation functional by SVD of the weighted design,
        # independently of the production covariance solve. Its one-norm bounds
        # amplification of a bounded perturbation to the sampled pressures.
        coefficients = weights
        if rank_two:
            design = np.column_stack([np.ones(len(q)), coords])
            root = np.sqrt(weights)
            coefficients = np.linalg.pinv(root[:,None]*design)[0]*root
        unrestricted_gain = float(np.abs(coefficients).sum())
        if amplification_limit is not None:
            fraction = ((amplification_limit - 1.)/(unrestricted_gain - 1.)
                        if unrestricted_gain > amplification_limit else 1.)
            coefficients = (1. - fraction)*weights + fraction*coefficients
            if np.abs(coefficients).sum() > amplification_limit + 1.e-10:
                raise ArithmeticError("stencil exceeds its allowed pressure amplification")
        intercept = float(coefficients @ values)
        np.testing.assert_allclose(intercept, observed[i], rtol=3.e-9, atol=3.e-8)
        np.testing.assert_allclose(coefficients.sum(), 1., atol=1.e-10)
        rows.append(dict(index=i, neighbours=len(q), support='plane' if rank_two else 'mean',
                         min_sample_pa=float(values.min()), max_sample_pa=float(values.max()),
                         mean_pa=float(weights@values), affine_pa=intercept,
                         outside_sample_range_pa=float(max(0.,intercept-values.max(),values.min()-intercept)),
                         amplification=float(np.abs(coefficients).sum()),
                         production_difference_pa=float(observed[i]-intercept)))
        if amplification_limit is not None:
            rows[-1].update(unrestricted_gain=unrestricted_gain, affine_fraction=fraction)
    return rows


def measure(snapshot, amplification_limit=None):
    with np.load(snapshot,allow_pickle=False) as data:
        control = json.loads(data['controls_json'].item())
        case = build_case(control['dx'],control['u_mean'],control['c0'],control['ratio'],control['ae'],control['ramp_time'])
        case.half_cell_clamp = case.reflected_outlet = True
        case.beam_pressure_amplification_limit = amplification_limit
        case.affine_beam_pressure = case.fluid_side_beam_pressure = True
        state = initial_state(case)
        for key in STATE_FIELDS:
            setattr(state,key,torch.from_numpy(data[key].copy()))
        for key in ('time','inflow_deficit','aitken_omega'):
            setattr(state,key,float(data[key].item()))
    start = state.time
    original = coupling.boundary_pressure_from_fluid
    rows = []

    def record(pos, pressure, wall, offset, pairs, h, **kwargs):
        result = original(pos,pressure,wall,offset,pairs,h,**kwargs)
        if not rows:
            if kwargs['vel'] is not None or not (kwargs['fluid_side_only'] and kwargs['affine_fit']):
                raise ValueError("expected selected fluid pressure with no impedance term")
            rows.extend(pressure_stations(pos.numpy(),pressure.numpy(),wall[offset:].numpy(),
                                          kwargs['normals'].numpy(),h,result[0].numpy(),amplification_limit))
        return result

    with patch.object(coupling, 'boundary_pressure_from_fluid', record):
        coupling.step_fsi2_strong(state,case,case.dt(),interface_solver='aitken',
                                  max_iter=control['max_iter'],tol=control['tol'])
    return dict(start_s=start, fluid_spacing_m=case.dx, stations=rows,
                **({'amplification_limit':amplification_limit} if amplification_limit is not None else {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--amplification-limit', type=float)
    parser.add_argument('--check-against',type=Path)
    args = parser.parse_args()
    result = measure(args.snapshot,args.amplification_limit)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("developed pressure stencil differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
