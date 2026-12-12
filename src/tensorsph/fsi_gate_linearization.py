"""Matched gate energy derivatives and a conservative periodic SPH/rod reference.

This is not the Antoci free-surface/Adami boundary solver. Interpolated gate
samples participate in the C17 pressure energy; their quadrature masses are
not structural inertia. Only small CPU FP64 reference systems are supported.
"""
from __future__ import annotations

import math

import torch
from torch.func import grad, jvp

from .fsi_elastic_gate import rod_energy, rod_nodal_mass
from .wcsph.implicit_pressure import PeriodicPressure


def _angles(s, case):
    r = torch.linalg.vector_norm(s, dim=1)
    t = s / r[:, None]
    theta = torch.atan2(t[1:, 0]*t[:-1, 1]-t[1:, 1]*t[:-1, 0],
                        (t[1:]*t[:-1]).sum(1).clamp(-1., 1.))
    if case.clamped_base:
        theta = torch.cat((torch.atan2(t[:1, 0], t[:1, 1]), theta))
    return r, theta


def _check_rod(x, case):
    if (x.shape != (case.n_gate_nodes, 2) or x.dtype != torch.float64
            or x.device.type != 'cpu' or not bool(torch.isfinite(x).all())):
        raise ValueError('finite CPU FP64 rod nodes required')
    if (case.n_gate_nodes < 3 or not all(math.isfinite(z) and z > 0 for z in
            (case.gate_height, case.gate_stiffness_axial(), case.gate_stiffness_bending()))):
        raise ValueError('invalid rod material or geometry')
    s = x.diff(dim=0)
    if bool((torch.linalg.vector_norm(s, dim=1) <= 1e-9).any()):
        raise ValueError('collapsed rod segment')
    if bool((_angles(s, case)[1].abs() >= math.pi-1e-6).any()):
        raise ValueError('rod angle branch cut unsupported')


def _coeff(theta, case):
    if case.clamped_base:
        return theta-torch.cat((theta[1:], theta.new_zeros(1)))
    return torch.cat((-theta[:1], theta[:-1]-theta[1:], theta[-1:]))


def _scatter(g):
    # Negative gradient of energy with s_k=x_{k+1}-x_k.
    return torch.cat((g[:1], g[1:]-g[:-1], -g[-1:]))


def _rod(x, case, direction=None):
    s = x.diff(dim=0)
    r, theta = _angles(s, case)
    l0 = case.gate_height/(case.n_gate_nodes-1)
    ks = case.gate_stiffness_axial()/l0
    kb = case.gate_stiffness_bending()/l0
    a = torch.stack((s[:, 1], -s[:, 0]), 1)/r[:, None].square()
    c = _coeff(theta, case)
    g = ks*(1-l0/r)[:, None]*s+kb*c[:, None]*a
    if direction is None:
        return _scatter(g)
    ds = direction.diff(dim=0)
    radial = (s*ds).sum(1)
    da = (torch.stack((ds[:, 1], -ds[:, 0]), 1)/r[:, None].square()
          -2*radial[:, None]/r[:, None].square()*a)
    dangle = (a*ds).sum(1)
    dt = dangle.diff()
    if case.clamped_base:
        dt = torch.cat((dangle[:1], dt))
    dg = (ks*((1-l0/r)[:, None]*ds+(l0*radial/r.pow(3))[:, None]*s)
          +kb*(_coeff(dt, case)[:, None]*a+c[:, None]*da))
    return _scatter(dg)


def rod_action(x, v, case, *, backend='analytic', fd_step=1e-6):
    """Unmasked force Jacobian action for the existing stretch/bend energy."""
    _check_rod(x, case)
    if v.shape != x.shape or v.dtype != x.dtype or v.device != x.device:
        raise ValueError('matching rod direction required')
    if not bool(torch.isfinite(v).all()):
        raise ValueError('nonfinite direction')
    if backend == 'analytic':
        return _rod(x, case, v)
    if backend == 'ad':
        return jvp(lambda z: -grad(lambda y: rod_energy(y, case))(z), (x,), (v,))[1]
    if backend != 'fd' or not math.isfinite(fd_step) or fd_step <= 0:
        raise ValueError('unknown backend or invalid FD step')
    v = v-v.mean(0)
    norm = float(v.abs().max())
    if norm == 0:
        return torch.zeros_like(v)
    h = fd_step*case.gate_height/(case.n_gate_nodes-1)/norm
    _check_rod(x+h*v, case)
    _check_rod(x-h*v, case)
    return (_rod(x+h*v, case)-_rod(x-h*v, case))/(2*h)


class CoupledGate:
    """Joint reference: pressure samples at W@rod, force transfer W.T@F.

    State q=[fluid particles; structural nodes]. Pressure masses cover fluid
    and gate samples; structural inertia uses the actual rod nodal masses.
    The first structural node is fixed. No gravity, viscosity or free surface.
    """

    def __init__(self, pressure: PeriodicPressure, weights, case):
        nr = case.n_gate_nodes
        if (weights.ndim != 2 or weights.shape[1] != nr or weights.shape[0] == 0
                or weights.dtype != torch.float64 or weights.device.type != 'cpu'
                or not bool(torch.isfinite(weights).all() and (weights >= 0).all())
                or not torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0]),
                                      atol=1e-12, rtol=0.)):
            raise ValueError('invalid interpolation matrix')
        self.nf = len(pressure.mass)-len(weights)
        if self.nf < 1:
            raise ValueError('fluid particles required')
        self.pressure, self.W, self.case = pressure, weights.detach().clone(), case
        self.mass = torch.cat((pressure.mass[:self.nf], rod_nodal_mass(case)))
        if not bool(torch.isfinite(self.mass).all() and (self.mass > 0).all()):
            raise ValueError('positive finite inertial masses required')
        self.free = torch.ones((len(self.mass), 2), dtype=torch.bool)
        self.free[self.nf] = False

    def map(self, q):
        return torch.cat((q[:self.nf], self.W@q[self.nf:]))

    def pullback(self, f):
        return torch.cat((f[:self.nf], self.W.T@f[self.nf:]))

    def _check(self, q):
        if (q.shape != (len(self.mass), 2) or q.dtype != torch.float64
                or q.device.type != 'cpu' or not bool(torch.isfinite(q).all())):
            raise ValueError('finite CPU FP64 coupled positions required')
        _check_rod(q[self.nf:], self.case)

    def force(self, q):
        """Unmasked total forces, including the constrained-node reaction term."""
        self._check(q)
        f = self.pullback(self.pressure.mass[:, None]*self.pressure.force(self.map(q)))
        return f+torch.cat((torch.zeros_like(q[:self.nf]), _rod(q[self.nf:], self.case)))

    def acceleration(self, q):
        return torch.where(self.free, self.force(q)/self.mass[:, None], 0.)

    def action(self, q, d, *, backend='analytic'):
        self._check(q)
        if d.shape != q.shape or d.dtype != q.dtype or d.device != q.device:
            raise ValueError('matching coupled direction required')
        if not bool(torch.isfinite(d).all()):
            raise ValueError('nonfinite direction')
        f = self.pullback(self.pressure.mass[:, None]*self.pressure.action(
            self.map(q), self.map(d), backend=backend))
        r = rod_action(q[self.nf:], d[self.nf:], self.case, backend=backend)
        return f+torch.cat((torch.zeros_like(d[:self.nf]), r))

    def energy(self, q, v):
        p = self.map(q)
        return (self.pressure.energy(p, torch.zeros_like(p))
                +float(rod_energy(q[self.nf:], self.case))
                +float(.5*(self.mass[:, None]*v.square()).sum()))

    def step(self, q, v, dt, *, backend='analytic', tol=1e-11, max_iterations=20):
        """Monolithic midpoint Newton-GMRES, no mutation on failure."""
        import numpy as np
        from scipy.sparse.linalg import LinearOperator, gmres

        self._check(q)
        if (v.shape != q.shape or v.dtype != q.dtype or v.device != q.device
                or not bool(torch.isfinite(v).all()) or bool(v[~self.free].any())):
            raise ValueError('invalid velocity or nonzero fixed-node velocity')
        if (not math.isfinite(dt) or dt <= 0 or not math.isfinite(tol) or tol <= 0
                or max_iterations < 1 or backend not in ('analytic', 'fd', 'ad')):
            raise ValueError('invalid solver controls')
        y = q+dt*v
        history = []
        count = 0
        scale = .5*dt**2

        def residual(z):
            return (z-q-dt*v-scale*self.acceleration(.5*(q+z)))[self.free]

        for it in range(max_iterations+1):
            r = residual(y)
            rn = float(r.abs().max())
            history.append(rn)
            if rn <= tol:
                self._check(y)
                return y, v+dt*self.acceleration(.5*(q+y)), dict(
                    corrections=it, krylov=count, residuals=history)
            if it == max_iterations or not math.isfinite(rn):
                break
            mid = .5*(q+y)

            def matvec(z):
                d = torch.zeros_like(q)
                d[self.free] = torch.from_numpy(np.asarray(z))
                a = self.action(mid, d, backend=backend)/self.mass[:, None]
                return (d-.5*scale*a)[self.free].numpy()

            def callback(_):
                nonlocal count
                count += 1

            A = LinearOperator((r.numel(), r.numel()), matvec=matvec, dtype=np.float64)
            rhs = -r.numpy()
            dx, info = gmres(A, rhs, rtol=1e-9, atol=1e-14, restart=30,
                             maxiter=10, callback=callback, callback_type='pr_norm')
            err = np.linalg.norm(matvec(dx)-rhs)
            if info != 0 or not np.isfinite(err) or err > max(1e-9*np.linalg.norm(rhs), 1e-14):
                raise RuntimeError(f'GMRES failed: info={info}, residual={err}')
            for ls in range(12):
                trial = y.clone()
                trial[self.free] += .5**ls*torch.from_numpy(dx)
                if float(residual(trial).abs().max()) < rn:
                    y = trial
                    break
            else:
                raise RuntimeError('coupled line search failed')
        raise RuntimeError(f'coupled Newton failed: {history[-1]}')
