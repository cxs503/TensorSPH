"""Finite-rotation rod equilibrium against the extensible cantilever boundary-value problem."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

if __package__:
    from .run_similarity_corrected import build_case
else:
    from run_similarity_corrected import build_case
from tensorsph.fsi2_turek_hron import beam_forces, beam_transverse_tip_equilibrium


def continuum(load_parameter, axial_strain):
    # Arc coordinate is undeformed length divided by L. No end couple.
    def rhs(s, z):
        theta, curvature = z[:2]
        stretch = 1.+axial_strain*np.sin(theta)
        return np.array([curvature, -load_parameter*stretch*np.cos(theta),
                         stretch*np.cos(theta), stretch*np.sin(theta)])

    def boundary(a, b):
        return np.array([a[0], b[1], a[2], a[3]])

    s = np.linspace(0., 1., 41)
    guess = np.array([np.arctan(load_parameter*s*(1.-.5*s)), load_parameter*(1.-s), s, .2*s**2])
    result = solve_bvp(rhs, boundary, s, guess, tol=1e-9)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[[2,3,0],-1]


def measure(case, parameter):
    length = case.beam_length
    load = parameter*case.beam_stiffness_bending()/length**2
    reference = continuum(parameter, load/case.beam_stiffness_axial())
    nodes = beam_transverse_tip_equilibrium(case, load)
    nodal_load = nodes.new_zeros(nodes.shape)
    nodal_load[-1,1] = load
    residual = float(beam_forces(nodes,case,nodal_load)[1:].abs().max())/abs(load)
    if residual > 1e-7:
        raise ValueError("production nodal forces fail static equilibrium")
    tip = ((nodes[-1]-nodes[0])/length).cpu().numpy()
    tangent = (nodes[-1]-nodes[-2]).cpu().numpy()
    return dict(segments=len(nodes)-1, half_cell_clamp=case.half_cell_clamp,
                load_parameter=parameter, load_N=load, length_m=length,
                EI_N_m2=case.beam_stiffness_bending(), EA_N=case.beam_stiffness_axial(),
                reference_tip_over_L=reference[:2].tolist(), tip_over_L=tip.tolist(),
                reference_tip_angle_rad=float(reference[2]), last_segment_angle_rad=float(np.arctan2(tangent[1], tangent[0])),
                transverse_relative_error=float(tip[1]/reference[1]-1.),
                axial_position_error_over_L=float(tip[0]-reference[0]), max_free_force_over_load=residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-archive", action="store_true")
    args = parser.parse_args()
    base = build_case(.02,.2,5.,10.)
    rows = [measure(replace(base,n_beam_nodes=n+1,half_cell_clamp=half),p)
            for p in (.1,1.,3.,10.) for n in (8,16,32,64) for half in (False,True)]
    if args.check_archive:
        path = Path(__file__).resolve().parents[2]/"docs/xval_fsi2/assets/nonlinear_cantilever_tip.json"
        expected = json.loads(path.read_text())
        for row, ref in zip(rows, expected, strict=True):
            for key in row:
                np.testing.assert_allclose(row[key],ref[key],rtol=1e-7,atol=1e-10)
    print(json.dumps(rows,indent=2,allow_nan=False))
