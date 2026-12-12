"""Matched coupled periodic pressure/elastic rod trajectories; CPU evidence."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.integrate import solve_ivp
from tensorsph.fsi_elastic_gate import ElasticGateCase, interpolation_matrix
from tensorsph.fsi_gate_linearization import CoupledGate, rod_action
from tensorsph.wcsph.implicit_pressure import PeriodicPressure, PressureConfig

D = torch.float64
MODES = ('analytic', 'fd', 'ad')


def case(n):
    t = torch.arange(n, dtype=D)/n
    fluid = torch.cartesian_prod(t[:-1], t)
    height = (n-1)/n
    cfg = ElasticGateCase(gate_height=height, n_gate_nodes=n//2+1,
                          gate_E=50., gate_thickness=.1, gate_rho=2.)
    rod = torch.stack((torch.full((cfg.n_gate_nodes,), height, dtype=D),
                       torch.linspace(0, height, cfg.n_gate_nodes, dtype=D)), 1)
    weights = interpolation_matrix(t, cfg.n_gate_nodes, height)
    q = torch.cat((fluid, rod))
    cloud = torch.cat((fluid, weights@rod))
    c = PressureConfig(1.3/n)
    p = PeriodicPressure(torch.ones(len(cloud), dtype=D), c)
    p = PeriodicPressure(p.mass*(1.08/float(p.density(cloud).mean())), c)
    op = CoupledGate(p, weights, cfg)
    v = torch.zeros_like(q)
    v[:op.nf, 0] = .05*torch.sin(2*torch.pi*fluid[:, 0])
    return op, q, v


def relative(a,b):
    return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b).clamp_min(1e-30))


def reference(op, q, v, final):
    def rhs(t, z):
        x, w = torch.from_numpy(z.reshape(2, -1, 2))
        return torch.stack((w, op.acceleration(x))).numpy().ravel()
    result = solve_ivp(rhs, (0, final), torch.stack((q, v)).numpy().ravel(),
                       method='DOP853', rtol=1e-12, atol=1e-14)
    if not result.success:
        raise RuntimeError(result.message)
    return torch.from_numpy(result.y[:, -1].copy()).reshape(2, -1, 2)


def trajectory(op, q, v, steps, final, mode, ref):
    x, w = q.clone(), v.clone()
    e0 = op.energy(x, w)
    p0 = (op.mass[:, None]*w).sum(0)
    impulse = torch.zeros(2, dtype=D)
    rows = []
    dt = final/steps
    for i in range(steps):
        xn, wn, info = op.step(x, w, dt, backend=mode)
        f = op.force(.5*(x+xn))
        impulse -= dt*f[op.nf]  # clamp reaction on the complete system
        x, w = xn, wn
        rows.append(dict(time=(i+1)*dt, **info, energy=op.energy(x,w),
                         momentum_defect=float(torch.linalg.vector_norm(
                             (op.mass[:, None]*w).sum(0)-p0-impulse)),
                         tip=float(x[-1,0]-q[-1,0]),
                         min_density=float(op.pressure.density(op.map(x)).min())))
    drift = max(abs(r['energy']/e0-1) for r in rows)
    momentum = max(r['momentum_defect'] for r in rows)
    vel_err = relative(w, ref[1])
    tip_ref = float(ref[0,-1,0]-q[-1,0])
    tip = rows[-1]['tip']
    tip_err = abs(tip-tip_ref)/max(abs(tip_ref),1e-14)
    assert drift < .01 and momentum < 1e-10 and vel_err < .01 and tip_err < .03
    assert min(r['min_density'] for r in rows) > op.pressure.cfg.rho0
    assert torch.equal(x[op.nf], q[op.nf]) and not bool(w[op.nf].any())
    return dict(velocity_error=vel_err, tip_error=tip_err, tip=tip, tip_ref=tip_ref,
                energy_drift=drift, momentum_defect=momentum, history=rows,
                corrections=sum(r['corrections'] for r in rows),
                krylov=sum(r['krylov'] for r in rows), state=torch.stack((x,w)).tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sizes', nargs='+', type=int, default=[6,8,12])
    p.add_argument('--output', default='c16_evidence.json')
    args = p.parse_args()
    torch.set_num_threads(1)
    out = dict(schema='adnum-c16/1', python=platform.python_version(), torch=torch.__version__,
               numpy=np.__version__, scipy=scipy.__version__, dtype='float64', threads=1,
               actions=[], trajectories=[], temporal=[], rod=[])
    for n in (9,33,129):
        cfg = ElasticGateCase(n_gate_nodes=n, gate_height=1., gate_E=50., gate_thickness=.1)
        z = torch.linspace(0,1,n,dtype=D)
        x = torch.stack((.05*z.square(),z),1)
        d = torch.randn(x.shape,dtype=D,generator=torch.Generator().manual_seed(12))
        ref = rod_action(x,d,cfg)
        for mode in MODES:
            def fn():
                return rod_action(x,d,cfg,backend=mode)
            fn()
            samples=[]
            for _ in range(7):
                start=time.perf_counter()
                val=fn()
                samples.append(time.perf_counter()-start)
            err=relative(val,ref)
            assert err<1e-7
            out['rod'].append(dict(nodes=n,mode=mode,seconds=samples,error=err))
    for n in args.sizes:
        op,q,v=case(n)
        d=torch.randn(q.shape,dtype=D,generator=torch.Generator().manual_seed(42))
        z=q+.0001*d
        ref=op.action(z,d)
        for mode in MODES:
            def fn():
                return op.action(z,d,backend=mode)
            fn()
            samples=[]
            for _ in range(7):
                start=time.perf_counter()
                val=fn()
                samples.append(time.perf_counter()-start)
            err=relative(val,ref)
            assert err<1e-7
            out['actions'].append(dict(n=n,fluid=op.nf,rod=len(q)-op.nf,mode=mode,
                                       seconds=samples,error=err))
        truth=reference(op,q,v,.04)
        for mode in MODES:
            trajectory(op,q,v,8,.04,mode,truth)
            samples=[]
            for _ in range(5):
                start=time.perf_counter()
                row=trajectory(op,q,v,8,.04,mode,truth)
                row['seconds']=time.perf_counter()-start
                samples.append(row)
            out['trajectories'].append(dict(n=n,fluid=op.nf,rod=len(q)-op.nf,mode=mode,
                                            samples=samples))
            print(n,mode,1000*statistics.median(r['seconds'] for r in samples),flush=True)
        Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    op,q,v=case(6)
    truth=reference(op,q,v,.04)
    for steps in (8,16,32):
        out['temporal'].append(dict(steps=steps,**trajectory(op,q,v,steps,.04,'analytic',truth)))
    Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
