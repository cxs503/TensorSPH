import numpy as np
import pytest
import torch
from torch.func import grad

from examples.adnum_c16 import case, reference, relative, trajectory
from tensorsph.fsi_elastic_gate import ElasticGateCase, rod_energy
from tensorsph.fsi_gate_linearization import _rod, rod_action


@pytest.mark.parametrize('clamp', [True, False])
@pytest.mark.parametrize('n', [5, 13])
def test_rod_force_and_action(n, clamp):
    cfg = ElasticGateCase(n_gate_nodes=n, clamped_base=clamp,
                          gate_height=1., gate_E=50., gate_thickness=.1)
    z = torch.linspace(0, 1, n, dtype=torch.float64)
    q = torch.stack((.12*z.square(), z), 1)
    v = torch.randn(q.shape, dtype=q.dtype, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(_rod(q,cfg), -grad(lambda x: rod_energy(x,cfg))(q),
                               rtol=1e-10, atol=1e-11)
    a = rod_action(q,v,cfg)
    for mode in ('ad','fd'):
        assert relative(rod_action(q,v,cfg,backend=mode),a)<1e-7
    torch.testing.assert_close(a.sum(0),torch.zeros(2,dtype=q.dtype),atol=1e-11,rtol=0.)


def test_transfer_virtual_work_and_cross_blocks():
    op,q,_ = case(6)
    g = torch.Generator().manual_seed(11)
    d = torch.randn(q.shape,dtype=q.dtype,generator=g)
    q = q+.0001*d
    f = torch.randn(op.map(q).shape,dtype=q.dtype,generator=g)
    torch.testing.assert_close((f*op.map(d)).sum(),(op.pullback(f)*d).sum())
    torch.testing.assert_close(op.pullback(f).sum(0),f.sum(0))
    fluid, rod = d.clone(),d.clone()
    fluid[op.nf:] = 0
    rod[:op.nf] = 0
    a = op.action(q,fluid,backend='ad')
    b = op.action(q,rod,backend='ad')
    assert float(a[op.nf:].norm())>1e-8 and float(b[:op.nf].norm())>1e-8
    torch.testing.assert_close((rod*a).sum(),(fluid*b).sum(),atol=1e-10,rtol=1e-11)
    torch.testing.assert_close(op.force(q).sum(0),torch.zeros(2,dtype=q.dtype),
                               atol=1e-11,rtol=0.)


def test_force_energy_direction():
    op,q,v = case(6)
    d = torch.randn(q.shape,dtype=q.dtype,generator=torch.Generator().manual_seed(9))
    q = q+.001*d
    eps = 1e-7
    z = torch.zeros_like(v)
    finite = (op.energy(q+eps*d,z)-op.energy(q-eps*d,z))/(2*eps)
    assert abs(finite+float((op.force(q)*d).sum()))<1e-7


@pytest.mark.parametrize('mode',['analytic','fd','ad'])
def test_coupled_trajectory(mode):
    op,q,v = case(6)
    ref = reference(op,q,v,.04)
    r = trajectory(op,q,v,8,.04,mode,ref)
    assert r['tip_error']<.03 and r['velocity_error']<.01
    assert max(h['residuals'][-1] for h in r['history'])<=1e-11


def test_fail_closed_and_no_ad(monkeypatch):
    import tensorsph.fsi_gate_linearization as mod
    import tensorsph.wcsph.implicit_pressure as pressure_mod
    def forbidden(*args,**kwargs):
        raise AssertionError('AD invoked')
    monkeypatch.setattr(mod,'jvp',forbidden)
    monkeypatch.setattr(mod,'grad',forbidden)
    monkeypatch.setattr(pressure_mod,'jvp',forbidden)
    op,q,v = case(6)
    for mode in ('analytic','fd'):
        op.step(q,v,.005,backend=mode)
    q0,v0 = q.clone(),v.clone()
    with pytest.raises(RuntimeError):
        op.step(q,v,.1,tol=1e-16,max_iterations=1)
    assert torch.equal(q,q0) and torch.equal(v,v0)
    with pytest.raises(ValueError,match='collapsed'):
        rod_action(torch.zeros_like(q[op.nf:]),v[op.nf:],op.case)


def test_temporal_refinement():
    op,q,v = case(6)
    ref = reference(op,q,v,.04)
    errs = [trajectory(op,q,v,n,.04,'analytic',ref)['velocity_error'] for n in (8,16,32)]
    assert min(np.log2(errs[i]/errs[i+1]) for i in (0,1))>1.9


def test_independent_block_and_beam_anchors():
    from examples.adnum_c16_diagnostics import beam, blocks
    assert max(r['relative_error'] for r in blocks(6)) < 1e-7
    errors = [beam(n)['continuum_error'] for n in (9, 33, 129)]
    assert errors[2] < .02 and errors[2] < errors[1] < errors[0]
