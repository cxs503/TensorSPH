from dataclasses import replace

import numpy as np
import pytest
import torch

from tensorsph.fsi2_turek_hron import FSI2Case, beam_initial_nodes, beam_transverse_tip_equilibrium
from tensorsph.fsi_elastic_gate import elastica_tip


@pytest.mark.parametrize("half",[False, True])
def test_linear_limit_matches_discrete_rotational_springs(half):
    case = replace(FSI2Case(), n_beam_nodes=13, half_cell_clamp=half)
    l, ei, n = case.beam_length, case.beam_stiffness_bending(), 12
    force = 1e-5*ei/l**2
    initial = beam_initial_nodes(case,case.device)
    torch.testing.assert_close(beam_transverse_tip_equilibrium(case,0.), initial)
    clamp_factor = 1. if half else 1.+1.5/n
    expected = l**3/(3.*ei)*(clamp_factor+.5/n**2)
    for p in (force, -force):
        nodes = beam_transverse_tip_equilibrium(case,p)
        assert float((nodes[-1,1]-initial[-1,1])/p) == pytest.approx(expected, rel=1e-8)
    with pytest.raises(ValueError,match="finite"):
        beam_transverse_tip_equilibrium(case,float("nan"))


def test_extensible_continuum_reduces_to_the_independent_inextensible_elastica():
    from benchmarks.xval_fsi2.verify_nonlinear_tip_equilibrium import continuum
    for p in (.1, 1., 3.):
        ref = elastica_tip(p, 1., 1.)
        np.testing.assert_allclose(continuum(p,0.), [ref['tip_x'],ref['tip_y'],ref['tip_angle']],atol=1e-9)
