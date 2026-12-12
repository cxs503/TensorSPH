"""CPU C17 matched derivative actions and nonlinear periodic pressure trajectories."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.integrate import solve_ivp
from tensorsph.wcsph.implicit_pressure import PeriodicPressure, PressureConfig

D = torch.float64
MODES = ('analytic', 'fd', 'ad')


def case(n):
    t = torch.arange(n, dtype=D)/n
    x = torch.cartesian_prod(t, t)
    c = PressureConfig(1.3/n)
    op = PeriodicPressure(torch.ones(len(x), dtype=D), c)
    op = PeriodicPressure(op.mass*(1.08/float(op.density(x).mean())), c)
    v = torch.zeros_like(x)
    v[:, 0] = .01*torch.sin(2*torch.pi*x[:, 0])
    return op, x, v


def reference(op, x, v, final):
    def rhs(t, q):
        z = torch.from_numpy(q.reshape(2, -1, 2))
        return torch.stack((z[1], op.force(z[0]))).numpy().ravel()
    result = solve_ivp(rhs, (0, final), torch.stack((x, v)).numpy().ravel(),
                       method='DOP853', rtol=1e-12, atol=1e-14)
    if not result.success:
        raise RuntimeError(result.message)
    return torch.from_numpy(result.y[:, -1].copy()).reshape(2, -1, 2)


def trajectory(op, x, v, steps, final, mode, ref):
    q, w = x.clone(), v.clone()
    energy0 = op.energy(q, w)
    p0 = (op.mass[:, None]*w).sum(0)
    histories = []
    for i in range(steps):
        q, w, info = op.step(q, w, final/steps, backend=mode)
        histories.append(dict(step=i+1, **info, energy=op.energy(q, w),
                              momentum_error=float(torch.linalg.vector_norm(
                                  (op.mass[:, None]*w).sum(0)-p0)),
                              min_density=float(op.density(q).min())))
    error = float(torch.linalg.vector_norm(w-ref[1])/torch.linalg.vector_norm(ref[1]))
    drift = max(abs(h['energy']/energy0-1) for h in histories)
    momentum = max(h['momentum_error'] for h in histories)
    assert drift < .01 and momentum < 1e-10
    assert min(h['min_density'] for h in histories) > op.cfg.rho0
    return dict(velocity_relative_error=error, energy_drift=drift,
                momentum_error=momentum, corrections=sum(h['corrections'] for h in histories),
                krylov=sum(h['krylov'] for h in histories), history=histories,
                position=q.tolist(), velocity=w.tolist())


def lattice_frequency(op, x):
    """Independent scalar Fourier symbol of the uniform lattice pressure force."""
    m = float(op.mass[0])
    c = op.cfg
    rho = float(op.density(x).mean())
    d = (x[0]-x[1:]).numpy()
    d -= c.length*np.rint(d/c.length)
    r = np.linalg.norm(d, axis=1)
    t = np.maximum(1-r/(2*c.h), 0.)
    a = 7/(4*math.pi)
    gx = -5*a/c.h**4*t**3*d[:, 0]
    hxx = -5*a/c.h**4*t**3+7.5*a/c.h**5*t**2*d[:, 0]**2/r
    p = c.bulk_modulus*((rho/c.rho0)**c.gamma-1)
    Q = p/rho**2
    dQ = c.c0**2*(rho/c.rho0)**(c.gamma-1)/rho**2-2*p/rho**3
    phase = np.exp(-2j*math.pi*d[:, 0])
    density_action = m*np.sum(gx*(1-phase))
    lam = -m*np.sum(2*Q*hxx*(1-phase)+dQ*density_action*gx*(1+phase))
    assert abs(lam.imag) < 1e-10 and lam.real < 0
    return math.sqrt(-lam.real)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, nargs='+', default=[6, 8, 12])
    p.add_argument('--output', default='c17_evidence.json')
    a = p.parse_args()
    torch.set_num_threads(1)
    data = dict(schema='adnum-c17/1', scope='isolated production-kernel excerpt replay',
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, threads=1, dtype='float64', machine=platform.machine(),
                actions=[], trajectories=[], temporal=[], lattice=[])
    for n in a.n:
        op, x, v = case(n)
        direction = torch.randn(x.shape, dtype=D, generator=torch.Generator().manual_seed(42))
        pos = x+.0001*direction
        ref = op.action(pos, direction)
        for mode in MODES:
            op.action(pos, direction, backend=mode)
            samples = []
            for _ in range(7):
                t = time.perf_counter()
                out = op.action(pos, direction, backend=mode)
                samples.append(time.perf_counter()-t)
            err = float(torch.linalg.vector_norm(out-ref)/torch.linalg.vector_norm(ref))
            assert err < 1e-7
            data['actions'].append(dict(n=n*n, backend=mode, seconds=samples, error=err))
        freq = lattice_frequency(op, x)
        action = op.action(x, v)
        err = float(torch.linalg.vector_norm(action+freq**2*v)/torch.linalg.vector_norm(action))
        assert err < 1e-10
        data['lattice'].append(dict(n=n*n, omega=freq, error=err))
        end = .04
        truth = reference(op, x, v, end)
        for mode in MODES:
            trajectory(op, x, v, 4, end, mode, truth)
            rows = []
            for _ in range(5):
                t = time.perf_counter()
                row = trajectory(op, x, v, 4, end, mode, truth)
                row['seconds'] = time.perf_counter()-t
                rows.append(row)
            assert max(r['velocity_relative_error'] for r in rows) < .01
            data['trajectories'].append(dict(n=n*n, backend=mode, samples=rows))
            print(n*n, mode, statistics.median(r['seconds'] for r in rows), flush=True)
        Path(a.output).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    op, x, v = case(6)
    truth = reference(op, x, v, .08)
    for steps in (4, 8, 16):
        row = trajectory(op, x, v, steps, .08, 'analytic', truth)
        data['temporal'].append(dict(steps=steps, **row))
    Path(a.output).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
