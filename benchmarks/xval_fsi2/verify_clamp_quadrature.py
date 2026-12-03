"""Compare clamp quadrature against static and dynamic Euler–Bernoulli references."""
import json
import math
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from run_similarity_corrected import build_case
from tensorsph.fsi2_modal import _mass_normalized_stiffness, free_decay_period
from tensorsph.fsi2_turek_hron import beam_max_frequency


def measure(case):
    stiffness, mass = _mass_normalized_stiffness(case)
    bending = stiffness[1::2, 1::2]
    transverse_mass = mass[1::2]
    elastic = bending * np.sqrt(np.outer(transverse_mass, transverse_mass))
    unit_load = np.zeros(len(elastic))
    unit_load[-1] = 1.
    compliance = float(np.linalg.solve(elastic, unit_load)[-1])
    length = case.beam_length
    ei = case.beam_E * case.beam_thickness**3 / 12.
    analytical = length**3 / (3 * ei)
    segments = len(elastic)
    # Tip compliance by virtual work in the individual rotational springs.
    weight = 2 if case.half_cell_clamp else 1
    discrete = (length / segments)**3 / ei * (
        segments**2 / weight + sum(i*i for i in range(1, segments))
    )
    beta = [brentq(lambda x: math.cos(x)*math.cosh(x)+1, a, b)
            for a, b in ((1., 2.), (4., 5.), (7., 8.))]
    frequency = np.sqrt(np.linalg.eigvalsh(bending)[:3]) / (2*math.pi)
    scale = math.sqrt(ei / (case.beam_rho * case.beam_thickness)) / (2*math.pi*length**2)
    modes = [dict(mode=k, reference_hz=root**2*scale, solver_hz=float(f),
                  relative_error=float(f/(root**2*scale)-1))
             for k, (root, f) in enumerate(zip(beta, frequency), 1)]
    return dict(segments=segments, half_cell_clamp=case.half_cell_clamp,
                compliance_m_per_N=compliance, continuum_m_per_N=analytical,
                virtual_work_m_per_N=discrete, compliance_relative_error=compliance/analytical-1,
                modes=modes, highest_rad_s=beam_max_frequency(case),
                hessian_highest_rad_s=float(np.sqrt(np.linalg.eigvalsh(stiffness)[-1])))


if __name__ == "__main__":
    base = build_case(.02, .2, 5., 10.)
    output = [measure(replace(base, n_beam_nodes=n+1, half_cell_clamp=half))
              for n in (8, 16, 32, 64) for half in (False, True)]
    for row in output:
        if row["segments"] == 16:
            case = replace(base, n_beam_nodes=17, half_cell_clamp=row["half_cell_clamp"])
            row["free_decay"] = free_decay_period(case, amplitude_frac=0.0001, periods=3.)
    print(json.dumps(output, indent=2, allow_nan=False))
