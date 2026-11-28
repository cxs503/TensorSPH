"""Row-resolved inward and outward heat at fixed slab temperatures (unit thickness)."""
import argparse
import json
import math

import torch

from tensorsph.heat_conduction_2d import (
    lattice_diffusion_factor_2d, lattice_offsets, stencil_rhs_2d,
    stencil_rhs_with_wall_power_2d, stencil_x_face_power_2d,
)


def reference(y, dx, end, *, stored_mode=False):
    # T = 1-x + sin(pi*x)*cos(2*pi*y)*exp(-5*pi²*t).
    # Average the inward Fourier flux over each physical wall segment first.
    if stored_mode:
        # sin(3πx)cos(4πy) and sin(5πx) have the same Laplacian eigenvalue.
        # The latter contributes a nonzero mean flux at both walls.
        rate = 25*math.pi**2
        row_cosine = math.sin(2*math.pi*dx)/(2*math.pi*dx)*torch.cos(4*math.pi*y)
        amplitude = -math.pi*(3*row_cosine + 5*.15)
    else:
        rate = 5*math.pi**2
        amplitude = -math.pi*math.sin(math.pi*dx)/(math.pi*dx)*torch.cos(2*math.pi*y)
    result = []
    for bias in (1., -1.):
        # At most one reversal per row. Split the time integral at that root.
        ratio = -amplitude/bias
        root = torch.log(ratio.clamp_min(1.))/rate
        cut = root.clamp_max(end)
        def primitive(t):
            return dx*(bias*t-amplitude*torch.expm1(-rate*t)/rate)
        first = primitive(cut)
        last = primitive(y.new_tensor(end))-first
        result.append(torch.stack((first.clamp_min(0)+last.clamp_min(0),
                                   (-first).clamp_min(0)+(-last).clamp_min(0))))
    return torch.stack(result, dim=1)


def midpoint_steps(field, offsets, dx, walls, steps, dt, factor):
    """Yield updated temperature, midpoint field and uncalibrated wall power."""
    for _ in range(steps):
        predictor = stencil_rhs_2d(field, offsets, x_wall_temperatures=walls)
        midpoint = field+.5*dt/factor*predictor
        rhs, power = stencil_rhs_with_wall_power_2d(midpoint, offsets, dx, walls, power_by_row=True)
        field = field+dt/factor*rhs
        yield field, midpoint, power


def measure(n, *, stored_mode=False, section_budget=False):
    if section_budget and (not stored_mode or n % 8):
        raise ValueError("the section budget requires the stored mode and n divisible by eight")
    dx, end = 1/n, .012 if stored_mode else .04
    y = (torch.arange(n, dtype=torch.float64)+.5)*dx
    if stored_mode:
        field = (1-y + torch.cos(4*math.pi*y)[:, None]*torch.sin(3*math.pi*y)
                 + .15*torch.sin(5*math.pi*y))
    else:
        field = 1-y + torch.cos(2*math.pi*y)[:, None]*torch.sin(math.pi*y)
    initial = field
    walls = (1., 0.)
    offsets = lattice_offsets(dx, 1.3*dx)
    factor = lattice_diffusion_factor_2d(1.3, dx)
    steps = math.ceil(end/(.16*dx**2))
    dt = end/steps
    heat = field.new_zeros((2, 2, n))
    if section_budget:
        face = 3*n//8
        section_heat = field.new_zeros(2)
    for field, midpoint, power in midpoint_steps(initial, offsets, dx, walls, steps, dt, factor):
        if section_budget:
            power_x = stencil_x_face_power_2d(midpoint, offsets, dx, face, walls)
            section_heat[0] += dt/factor*power_x.clamp_min(0)
            section_heat[1] += dt/factor*(-power_x).clamp_min(0)
        heat[0] += dt/factor*power.clamp_min(0)
        heat[1] += dt/factor*(-power).clamp_min(0)
    expected = reference(y, dx, end, stored_mode=stored_mode)
    error = (heat-expected).abs()/dx
    stored = ((field-initial).sum()*dx**2).item()
    balance = stored - (heat[0]-heat[1]).sum()
    result = dict(n=n, steps=steps, row_in_error_J_m2=error[0].max().item(),
                row_out_error_J_m2=error[1].max().item(), balance_J=abs(balance.item()),
                inward_wall_heat_J=heat[0].sum(dim=1).tolist(),
                outward_wall_heat_J=heat[1].sum(dim=1).tolist())

    if stored_mode:
        exact = .15*2/(5*math.pi)*math.expm1(-25*math.pi**2*end)
        result.update(stored_heat_J=stored, analytic_stored_heat_J=exact,
                      storage_error_J=abs(stored-exact))
    if section_budget:
        # Integrating across y removes the transverse mode. At x=3/8,
        # q_x(t)=1-A exp(-rate*t) changes sign once within the interval.
        cut = face*dx
        rate = 25*math.pi**2
        amplitude = .15*5*math.pi*math.cos(5*math.pi*cut)
        reversal = math.log(amplitude)/rate
        assert 0 < reversal < end
        def primitive(t):
            return t+amplitude*math.expm1(-rate*t)/rate
        leftward = -primitive(reversal)
        rightward = primitive(end)+leftward
        left_storage = .15*(1-math.cos(5*math.pi*cut))/(5*math.pi)*math.expm1(-rate*end)
        exact_storage = field.new_tensor([left_storage, exact-left_storage])
        change = (field-initial)*dx**2
        storage = torch.stack((change[:, :face].sum(), change[:, face:].sum()))
        wall_net = (heat[0]-heat[1]).sum(dim=1)
        section_net = section_heat[0]-section_heat[1]
        incoming = wall_net + torch.stack((-section_net, section_net))
        result.update(section_x=cut, reversal_reference_s=reversal,
                      section_right_left_J=section_heat.tolist(),
                      analytic_section_right_left_J=[rightward, leftward],
                      section_direction_error_J=(section_heat-field.new_tensor([rightward, leftward])).abs().max().item(),
                      subdomain_storage_J=storage.tolist(), analytic_subdomain_storage_J=exact_storage.tolist(),
                      subdomain_storage_error_J=(storage-exact_storage).abs().max().item(),
                      subdomain_balance_J=(storage-incoming).abs().max().item())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stored-mode", action="store_true",
                        help="superpose a fifth axial mode to test net stored heat")
    parser.add_argument("--section-budget", action="store_true",
                        help="use the stored mode and verify both sides of the x=3/8 cut")
    args = parser.parse_args()
    stored_mode = args.stored_mode or args.section_budget
    sizes = (16, 32, 64, 128) if stored_mode else (16, 32, 64)
    runs = [measure(n, stored_mode=stored_mode, section_budget=args.section_budget) for n in sizes]
    print(json.dumps(runs, indent=2, allow_nan=False))
    keys = ["row_in_error_J_m2", "row_out_error_J_m2"]
    if args.section_budget:
        keys.extend(("section_direction_error_J", "subdomain_storage_error_J"))
        assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
    if stored_mode:
        keys.append("storage_error_J")
    for key in keys:
        assert all(b[key] < a[key] for a, b in zip(runs, runs[1:]))
        # The coarse grid has only 3.2 cells per half-wave of the fifth mode.
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs[-3:], runs[-2:]))
    assert max(row["balance_J"] for row in runs) < 1e-12
