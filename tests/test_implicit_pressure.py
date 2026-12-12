import numpy as np
import pytest
import torch
from examples.adnum_c17 import case, lattice_frequency, reference, trajectory
from tensorsph.wcsph.implicit_pressure import PressureConfig


@pytest.mark.parametrize('n', [6, 8, 12])
def test_matched_action(n):
    op, x, _ = case(n)
    v = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(42))
    x = x+.0001*v
    a = op.action(x, v)
    for mode in ('fd', 'ad'):
        b = op.action(x, v, backend=mode)
        assert float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a)) < 1e-7
    torch.testing.assert_close((op.mass[:, None]*a).sum(0), torch.zeros(2, dtype=x.dtype),
                               atol=1e-11, rtol=0.)


@pytest.mark.parametrize('mode', ['analytic', 'fd', 'ad'])
def test_invariants_and_trajectory(mode):
    op, x, v = case(6)
    assert float(op.force(x).abs().max()) < 1e-12
    torch.testing.assert_close(op.action(x, torch.ones_like(x), backend=mode),
                               torch.zeros_like(x), atol=1e-10, rtol=0.)
    ref = reference(op, x, v, .04)
    r = trajectory(op, x, v, 4, .04, mode, ref)
    assert r['velocity_relative_error'] < .01
    assert max(h['residuals'][-1] for h in r['history']) <= 1e-11


def test_lattice_and_time_order():
    op, x, v = case(6)
    omega = lattice_frequency(op, x)
    torch.testing.assert_close(op.action(x, v), -omega**2*v, rtol=1e-10, atol=1e-10)
    truth = reference(op, x, v, .08)
    errors = [trajectory(op, x, v, n, .08, 'analytic', truth)['velocity_relative_error']
              for n in (4, 8, 16)]
    assert min(np.log2(errors[i]/errors[i+1]) for i in (0, 1)) > 1.9


def test_no_ad_and_fail_closed(monkeypatch):
    import tensorsph.wcsph.implicit_pressure as mod
    def forbidden(*a, **kw):
        raise AssertionError('AD invoked')
    monkeypatch.setattr(mod, 'jvp', forbidden)
    op, x, v = case(6)
    original = x.clone()
    for mode in ('analytic', 'fd'):
        op.step(x, v, .01, backend=mode)
    with pytest.raises(RuntimeError, match='Newton failed'):
        op.step(x, v, .1, tol=1e-16, max_iterations=1)
    assert torch.equal(x, original)
    with pytest.raises(ValueError, match='coincident'):
        op.force(torch.zeros_like(x))
    with pytest.raises(ValueError, match='support'):
        PressureConfig(.25)


def test_hard_pressure_cut_branch():
    from tensorsph.wcsph.solver import tait_pressure
    from torch.func import jvp
    c = PressureConfig(.12)
    r = torch.tensor([c.rho0], dtype=torch.float64)
    one = torch.ones_like(r)
    exact = jvp(lambda x: tait_pressure(x, c), (r,), (one,))[1]
    h = 1e-7
    plus = (tait_pressure(r+h, c)-tait_pressure(r, c))/h
    minus = (tait_pressure(r, c)-tait_pressure(r-h, c))/h
    assert abs(float(exact)-c.c0**2) < 1e-12
    assert abs(float(plus)-c.c0**2) < 1e-6
    assert float(minus) == 0.


def test_mass_weighted_symmetry():
    op, x, _ = case(6)
    g = torch.Generator().manual_seed(9)
    d = torch.randn(x.shape, generator=g, dtype=x.dtype)
    v = torch.randn(x.shape, generator=g, dtype=x.dtype)
    x = x+.0001*v
    lhs = (op.mass[:, None]*v*op.action(x, d, backend='ad')).sum()
    rhs = (op.mass[:, None]*d*op.action(x, v)).sum()
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-12)
