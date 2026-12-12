"""Small periodic WCSPH pressure reference with matched implicit JVP backends.

2-D, fixed h, hard Tait pressure cut, inviscid and no walls. All unordered
pairs are enumerated (quadratic cost); no frozen neighbor truncation. The
existing explicit solver and its defaults are not changed. CPU FP64 only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.func import jvp

from . import kernels
from .solver import tait_pressure


@dataclass(frozen=True)
class PressureConfig:
    h: float
    length: float = 1.0
    rho0: float = 1.0
    c0: float = 1.0
    gamma: float = 7.0
    pressure_cut_width: float = 0.0

    def __post_init__(self):
        vals = (self.h, self.length, self.rho0, self.c0, self.gamma)
        if not all(math.isfinite(v) and v > 0 for v in vals):
            raise ValueError('positive finite parameters required')
        if 2*self.h >= self.length/2 or self.gamma <= 1 or self.pressure_cut_width != 0:
            raise ValueError('support must be below half box; gamma>1; hard cut only')

    @property
    def bulk_modulus(self):
        return self.rho0*self.c0**2/self.gamma


class PeriodicPressure:
    """Pressure-only reference, fixed positive masses, at most 256 particles."""

    def __init__(self, mass, config: PressureConfig):
        if (mass.ndim != 1 or not 2 <= mass.numel() <= 256
                or mass.dtype != torch.float64 or mass.device.type != 'cpu'
                or not bool(torch.isfinite(mass).all() and (mass > 0).all())):
            raise ValueError('2..256 positive CPU FP64 masses required')
        self.mass = mass.detach().clone()
        self.cfg = config
        self.i, self.j = torch.triu_indices(len(mass), len(mass), 1)

    def _delta(self, x):
        d = x[self.i]-x[self.j]
        return d-self.cfg.length*torch.round(d/self.cfg.length)

    def _check(self, x):
        if (x.shape != (len(self.mass), 2) or x.dtype != self.mass.dtype
                or x.device != self.mass.device or not bool(torch.isfinite(x).all())):
            raise ValueError('finite CPU FP64 positions (N,2) required')
        if bool((torch.linalg.vector_norm(self._delta(x), dim=1) < 1e-10*self.cfg.h).any()):
            raise ValueError('coincident particles unsupported')

    def _density(self, w):
        i, j, m = self.i, self.j, self.mass
        rho = m*kernels.self_contribution(m.new_tensor(self.cfg.h), 2, 'wendland')
        return rho.index_add(0, i, m[j]*w).index_add(0, j, m[i]*w)

    def _scatter(self, pair):
        i, j, m = self.i, self.j, self.mass
        return pair.new_zeros((len(m), 2)).index_add(0, i, -m[j, None]*pair).index_add(
            0, j, m[i, None]*pair)

    def _fields(self, x):
        d = self._delta(x)
        w, g = kernels.kernel_pairs(d, self.cfg.h, 2, 'wendland')
        raw = self._density(w)
        rho = raw.clamp_min(.1*self.cfg.rho0)
        p = tait_pressure(rho, self.cfg)
        a = p/rho.square()
        return d, g, raw, rho, p, a

    def _force(self, x):
        _, g, _, _, _, a = self._fields(x)
        return self._scatter((a[self.i]+a[self.j])[:, None]*g)

    def force(self, x):
        self._check(x)
        return self._force(x)

    def density(self, x):
        self._check(x)
        return self._fields(x)[3]

    def action(self, x, v, *, backend='analytic', fd_step=1e-6):
        """Apply acceleration Jacobian to v, including density and EOS derivatives."""
        self._check(x)
        if v.shape != x.shape or v.dtype != x.dtype or v.device != x.device:
            raise ValueError('matching position direction required')
        if not bool(torch.isfinite(v).all()):
            raise ValueError('nonfinite direction')
        return self._action(x, v, backend, fd_step)

    def _action(self, x, v, backend, fd_step):
        if backend == 'ad':
            return jvp(self._force, (x,), (v,))[1]
        if backend == 'fd':
            if not math.isfinite(fd_step) or fd_step <= 0:
                raise ValueError('positive finite FD step required')
            # A uniform translation has exactly zero effect on pair differences.
            # Remove it before differencing to avoid amplifying coordinate roundoff.
            v = v-v.mean(0)
            norm = float(v.abs().max())
            if norm == 0:
                return torch.zeros_like(x)
            e = fd_step*self.cfg.h/norm
            self._check(x+e*v)
            self._check(x-e*v)
            return (self._force(x+e*v)-self._force(x-e*v))/(2*e)
        if backend != 'analytic':
            raise ValueError('unknown derivative backend')
        d, g, raw, rho, p, a = self._fields(x)
        i, j, m, c = self.i, self.j, self.mass, self.cfg
        dd = v[i]-v[j]
        dw = (g*dd).sum(1)
        drho = torch.zeros_like(rho).index_add(0, i, m[j]*dw).index_add(0, j, m[i]*dw)
        drho = drho*(raw >= .1*c.rho0)
        dp = c.c0**2*(rho/c.rho0).pow(c.gamma-1)*drho*(rho >= c.rho0)
        da = dp/rho.square()-2*p*drho/rho.pow(3)
        r = torch.linalg.vector_norm(d, dim=1)
        t = (1-r/(2*c.h)).clamp_min(0)
        alpha = kernels.normalisation(2, 'wendland')
        dg = (-5*alpha/c.h**4*t.pow(3))[:, None]*dd
        dg = dg+(7.5*alpha/c.h**5*t.square()*(d*dd).sum(1)/r)[:, None]*d
        return self._scatter((da[i]+da[j])[:, None]*g+(a[i]+a[j])[:, None]*dg)

    def energy(self, x, v):
        """Kinetic + hard-Tait barotropic energy (floor inactive for positive p)."""
        rho = self.density(x).clamp_min(self.cfg.rho0)
        c = self.cfg
        e = c.bulk_modulus*(((rho/c.rho0).pow(c.gamma-1)-1)
                           / ((c.gamma-1)*c.rho0)+1/rho-1/c.rho0)
        return float((self.mass*(.5*v.square().sum(1)+e)).sum())

    def step(self, x, v, dt, *, backend='analytic', tol=1e-11, max_iterations=15):
        """Implicit midpoint with matrix-free Newton-GMRES; fail without mutation."""
        import numpy as np
        from scipy.sparse.linalg import LinearOperator, gmres

        self._check(x)
        if (v.shape != x.shape or v.dtype != x.dtype or v.device != x.device
                or not bool(torch.isfinite(v).all())):
            raise ValueError('matching finite velocities required')
        if (not math.isfinite(dt) or dt <= 0 or not math.isfinite(tol) or tol <= 0
                or max_iterations < 1 or backend not in ('analytic', 'ad', 'fd')):
            raise ValueError('invalid step controls')
        y = x+dt*v
        corrections = krylov = 0
        history = []
        scale = .5*dt**2

        def residual(z):
            mid = .5*(x+z)
            self._check(mid)
            return z-x-dt*v-scale*self._force(mid)

        for it in range(max_iterations+1):
            r = residual(y)
            rn = float(r.abs().max())
            history.append(rn)
            if rn <= tol:
                self._check(y)
                # Use the force update, avoiding subtractive cancellation in velocity.
                return y, v+dt*self._force(.5*(x+y)), dict(
                    corrections=corrections, krylov=krylov, residuals=history)
            if it == max_iterations or not math.isfinite(rn):
                break
            mid = .5*(x+y)

            def action(z):
                d = torch.from_numpy(np.asarray(z)).reshape_as(x)
                return (d-.5*scale*self._action(mid, d, backend, 1e-6)).numpy().ravel()

            def count(_):
                nonlocal krylov
                krylov += 1

            A = LinearOperator((x.numel(), x.numel()), matvec=action, dtype=np.float64)
            b = -r.numpy().ravel()
            dy, info = gmres(A, b, rtol=1e-9, atol=1e-14, restart=30,
                             maxiter=10, callback=count, callback_type='pr_norm')
            err = np.linalg.norm(action(dy)-b)
            if info != 0 or not np.isfinite(err) or err > max(1e-9*np.linalg.norm(b), 1e-14):
                raise RuntimeError(f'GMRES failed: info={info}, residual={err}')
            d = torch.from_numpy(dy).reshape_as(x)
            for ls in range(12):
                trial = y+(.5**ls)*d
                if float(residual(trial).abs().max()) < rn:
                    y = trial
                    break
            else:
                raise RuntimeError('midpoint line search failed')
            corrections += 1
        raise RuntimeError(f'midpoint Newton failed: {history[-1]}')
