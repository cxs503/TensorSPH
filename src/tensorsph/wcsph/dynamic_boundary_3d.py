"""Three-dimensional weakly compressible SPH with prescribed dynamic boundary particles.

Fluid particles precede prescribed walls. Both carry a time-evolved density.
Vertical axis is 1. Supply each unordered neighbour pair once, including
periodic seam pairs. The caller integrates fluid motion and wall density.
"""
import math

import torch

from ..threed.kernel3 import wendland_c2_gradient


def dynamic_boundary_rhs_3d(pos, vel, mass, density, pairs, fluid_count, *, h,
                            rho0, sound_speed, gravity, horizontal_periods,
                            gamma=7., alpha=.08, diffusion=.1):
    """Return density rate for all particles and acceleration for the fluid."""
    n = len(pos)
    if pos.shape != (n, 3) or vel.shape != pos.shape or mass.shape != (n,) or density.shape != (n,):
        raise ValueError("incompatible particle field shapes")
    if not 0 < fluid_count <= n or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("invalid fluid count or pair list")
    if not all(math.isfinite(v) and v > 0 for v in (h, rho0, sound_speed, gamma, *horizontal_periods)):
        raise ValueError("positive finite material, kernel and period values required")
    if len(horizontal_periods) != 2 or min(horizontal_periods) <= 4*h:
        raise ValueError("each horizontal period must exceed twice the kernel support")
    if not all(math.isfinite(v) and v >= 0 for v in (gravity, alpha, diffusion)):
        raise ValueError("gravity, artificial viscosity and diffusion must be nonnegative")
    i, j = pairs.unbind(1)
    d = pos[i] - pos[j]
    lx, ly = horizontal_periods
    box = pos.new_tensor([lx, 0., ly])
    delta = d - box*torch.round(d / pos.new_tensor([lx, 1., ly]))
    rr = delta.square().sum(1)
    valid = (rr < (2*h)**2) & ((i < fluid_count) | (j < fluid_count))
    i, j, delta, rr = i[valid], j[valid], delta[valid], rr[valid]
    grad = wendland_c2_gradient(delta, h)
    dv = vel[i]-vel[j]
    div = (dv*grad).sum(1)
    vol = mass/density
    rate = torch.zeros_like(density).index_add(0,i,density[i]*vol[j]*div)
    rate = rate.index_add(0,j,density[j]*vol[i]*div)
    denom = rr + .01*h*h
    if diffusion:
        # Diffuse the departure from the hydrostatic Tait profile. As in
        # inner-domain delta-SPH, omit diffusion at fluid sites touching walls.
        touches = torch.zeros(n,dtype=torch.bool,device=pos.device)
        touches[i[j >= fluid_count]] = True
        touches[j[i >= fluid_count]] = True
        both = (i < fluid_count) & (j < fluid_count)
        a, b = i[both], j[both]
        hydro = rho0 * torch.expm1(torch.log1p(gamma*gravity*(-pos[:,1]).clamp_min(0.)/sound_speed**2)/gamma)
        residual = density - hydro
        coefficient = -2*diffusion*h*sound_speed*(delta[both]*grad[both]).sum(1)/denom[both]
        flux = coefficient*(residual[b]-residual[a])
        mixing = torch.zeros_like(rate).index_add(0,a,vol[b]*flux).index_add(0,b,-vol[a]*flux)
        rate = rate + torch.where(touches,0.,mixing)
    pressure = rho0*sound_speed**2/gamma*((density/rho0).pow(gamma)-1.)
    acoustic = -alpha*sound_speed*h*(dv*delta).sum(1).clamp_max(0.)/(denom*.5*(density[i]+density[j]))
    coeff = (pressure[i]+pressure[j])/(density[i]*density[j]) + acoustic
    force = -coeff[:,None]*grad
    acc = torch.zeros_like(pos).index_add(0,i,mass[j,None]*force).index_add(0,j,-mass[i,None]*force)
    return rate, acc[:fluid_count] + pos.new_tensor([0.,-gravity,0.])
