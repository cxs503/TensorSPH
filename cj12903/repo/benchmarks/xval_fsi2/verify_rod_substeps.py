"""Audit rod subcycling against independent axial and bending difference matrices."""
import json
import math

import numpy as np
from scipy.linalg import eigh
import torch

from run_similarity_corrected import build_case
from tensorsph.fsi2_turek_hron import beam_advance, beam_initial_nodes, beam_max_frequency


def reference(case):
    n = case.n_beam_nodes-1
    h = case.beam_length/n
    # A maps free nodal displacements to segment differences with a fixed root.
    A = np.eye(n)-np.eye(n,k=-1)
    B = A @ A
    stiffness_x = case.beam_E*case.beam_thickness/h * (A.T@A)
    stiffness_y = case.beam_E*case.beam_thickness**3/(12*h**3) * (B.T@B)
    masses = np.full(n, case.beam_rho*case.beam_thickness*h)
    masses[-1] *= .5
    spectra = [eigh(k, np.diag(masses)) for k in (stiffness_x, stiffness_y)]
    axis = int(spectra[1][0][-1] > spectra[0][0][-1])
    old = max(np.linalg.eigvalsh(k)[-1] for k in (stiffness_x, stiffness_y))/masses[0]
    return spectra[0][0][0]**.5, spectra[axis][0][-1]**.5, axis, spectra[axis][1][:,-1], old**.5


def measure(case, free_run=False):
    axial, maximum, axis, shape, old = reference(case)
    count = case.rod_substeps_effective()
    dt = case.dt()/count
    prior = max(1, math.ceil(case.dt()*old/case.rod_stability_target - 1.e-12))
    r = dict(nodes=case.n_beam_nodes, dx_m=case.dx, beam_length_m=case.beam_length,
             thickness_m=case.beam_thickness, young_Pa=case.beam_E, density_kg_m3=case.beam_rho,
             dt_fluid_s=case.dt(), sound_speed_m_s=case.sound_speed, target=case.rod_stability_target,
             maximum_branch=("axial","bending")[axis], axial_reference_rad_s=axial,
             axial_formula_rad_s=case.beam_axial_frequency(), maximum_reference_rad_s=maximum,
             maximum_solver_rad_s=beam_max_frequency(case), uniform_mass_estimate_rad_s=old,
             previous_substeps=prior, substeps=count, reduced_step=dt*maximum,
             previous_reduced_step=case.dt()/prior*maximum)
    if free_run:
        initial = beam_initial_nodes(case, torch.device("cpu"))
        nodes = initial.clone()
        mode = torch.from_numpy(shape/np.abs(shape).max())
        nodes[1:,axis] += mode*1.e-8
        vel, load = torch.zeros_like(nodes), torch.zeros_like(nodes)
        displacements = []
        for _ in range(400):
            displacements.append(float((nodes-initial)[1:,axis] @ mode))
            nodes,vel = beam_advance(nodes,vel,load,case,dt)
        d = np.asarray(displacements)
        i = np.flatnonzero((d[:-1]<0) & (d[1:]>=0))
        times = dt*(i-d[i]/(d[i+1]-d[i]))
        measured = 2*math.pi*(len(times)-1)/(times[-1]-times[0])
        expected = 2*math.asin(dt*maximum/2)/dt
        r['free_run'] = dict(substeps=400, time_step_s=dt, complete_cycles=len(times)-1,
                             measured_rad_s=measured, symplectic_euler_reference_rad_s=expected,
                             relative_error=measured/expected-1)
    return r


if __name__ == "__main__":
    cases = [build_case(dx,.2,5.,ratio) for dx in (.02,.01,.005) for ratio in (1.,10.)]
    # Include a near-integer step decision at a specified acoustic speed.
    cases.append(build_case(.02,.2,4.715,1.))
    result = [measure(c,free_run=i in (0,4)) for i,c in enumerate(cases)]
    print(json.dumps(result,indent=2,allow_nan=False))
