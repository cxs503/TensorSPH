"""Independent cantilever tangent anchor and per-block coupling derivative audit."""
import json
from pathlib import Path

import torch
from examples.adnum_c16 import case, relative
from tensorsph.fsi_elastic_gate import ElasticGateCase
from tensorsph.fsi_gate_linearization import rod_action


def blocks(n):
    op, q, _ = case(n)
    d = torch.randn(q.shape, dtype=q.dtype, generator=torch.Generator().manual_seed(19))
    q = q+.0001*d
    rows = []
    for input_field in ('fluid', 'rod'):
        v = d.clone()
        if input_field == 'fluid':
            v[op.nf:] = 0.
        else:
            v[:op.nf] = 0.
        ref = op.action(q, v)
        for mode in ('ad', 'fd'):
            a = op.action(q, v, backend=mode)
            for output_field, sl in (('fluid', slice(None, op.nf)),
                                     ('rod', slice(op.nf, None))):
                error = relative(a[sl], ref[sl])
                assert error < 1e-7
                rows.append(dict(n=n, input=input_field, output=output_field,
                                 mode=mode, relative_error=error,
                                 reference_norm=float(ref[sl].norm())))
    return rows


def beam(n):
    """Linearized straight rod under tip force, closed-form discrete and EB anchors."""
    m = n-1
    cfg = ElasticGateCase(n_gate_nodes=n, gate_height=1., gate_E=50., gate_thickness=.1)
    y = torch.linspace(0, 1, n, dtype=torch.float64)
    q = torch.stack((torch.zeros_like(y), y), 1)
    k = torch.empty((m, m), dtype=q.dtype)
    for j in range(m):
        v = torch.zeros_like(q)
        v[j+1, 0] = 1.
        k[:, j] = -rod_action(q, v, cfg)[1:, 0]
    force = torch.zeros(m, dtype=q.dtype)
    force[-1] = 1e-6
    tip = float(torch.linalg.solve(k, force)[-1])
    EI = cfg.gate_stiffness_bending()
    discrete = 1e-6/EI/m**3*sum(i*i for i in range(1, m+1))
    continuum = 1e-6/(3*EI)
    error = abs(tip/discrete-1)
    assert error < 1e-7
    return dict(nodes=n, tip=tip, discrete=discrete, continuum=continuum,
                discrete_error=error, continuum_error=abs(tip/continuum-1))


if __name__ == '__main__':
    torch.set_num_threads(1)
    data = dict(blocks=[r for n in (6, 8, 12) for r in blocks(n)],
                beam=[beam(n) for n in (9, 33, 129)])
    assert data['beam'][-1]['continuum_error'] < .02
    Path('c16_diagnostics.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(data, indent=2))
