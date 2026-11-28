"""Row-resolved inward and outward heat at fixed slab temperatures (unit thickness)."""
import json
import math

import torch

from tensorsph.heat_conduction_2d import (
    lattice_diffusion_factor_2d, lattice_offsets, stencil_rhs_2d,
    stencil_rhs_with_wall_power_2d,
)


def reference(y, dx, end):
    # T = 1-x + sin(pi*x)*cos(2*pi*y)*exp(-5*pi²*t).
    # Average the inward Fourier flux over each physical wall segment first.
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


def measure(n):
    dx, end = 1/n, .04
    y = (torch.arange(n, dtype=torch.float64)+.5)*dx
    field = 1-y + torch.cos(2*math.pi*y)[:, None]*torch.sin(math.pi*y)
    initial = field
    walls = (1., 0.)
    offsets = lattice_offsets(dx, 1.3*dx)
    factor = lattice_diffusion_factor_2d(1.3, dx)
    steps = math.ceil(end/(.16*dx**2))
    dt = end/steps
    heat = field.new_zeros((2, 2, n))
    for _ in range(steps):
        predictor = stencil_rhs_2d(field, offsets, x_wall_temperatures=walls)
        midpoint = field+.5*dt/factor*predictor
        rhs, power = stencil_rhs_with_wall_power_2d(midpoint, offsets, dx, walls, power_by_row=True)
        field = field+dt/factor*rhs
        heat[0] += dt/factor*power.clamp_min(0)
        heat[1] += dt/factor*(-power).clamp_min(0)
    expected = reference(y, dx, end)
    error = (heat-expected).abs()/dx
    balance = (field-initial).sum()*dx**2 - (heat[0]-heat[1]).sum()
    return dict(n=n, steps=steps, row_in_error_J_m2=error[0].max().item(),
                row_out_error_J_m2=error[1].max().item(), balance_J=abs(balance.item()),
                inward_wall_heat_J=heat[0].sum(dim=1).tolist(),
                outward_wall_heat_J=heat[1].sum(dim=1).tolist())


if __name__ == "__main__":
    runs = [measure(n) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("row_in_error_J_m2", "row_out_error_J_m2"):
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs, runs[1:]))
    assert max(row["balance_J"] for row in runs) < 1e-12
