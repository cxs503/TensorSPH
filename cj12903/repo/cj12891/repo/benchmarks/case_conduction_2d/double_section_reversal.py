"""Three signed section heats in a periodic-y slab with fixed-temperature walls."""
import json
import math

import torch

from tensorsph.heat_conduction_2d import (
    lattice_diffusion_factor_2d, lattice_offsets, stencil_x_face_power_2d,
)
if __package__:
    from .transient_wall_counterflow import midpoint_steps
else:
    from transient_wall_counterflow import midpoint_steps


def measure(n):
    dx, end, face = 1/n, .025, 3*n//8
    roots = torch.tensor([.003, .015], dtype=torch.float64)
    modes = roots.new_tensor([3., 5.])*math.pi
    # P(t) = 1 - sum(C_m exp(-m²t)); enforce both analytical zeros.
    coefficients = torch.linalg.solve(torch.exp(-roots[:, None]*modes**2), torch.ones_like(roots))
    amplitudes = coefficients/(modes*torch.cos(modes*face*dx))
    x = (torch.arange(n, dtype=roots.dtype)+.5)*dx
    initial = (1-x + torch.cos(4*math.pi*x[:, None])*torch.sin(3*math.pi*x)
               + amplitudes @ torch.sin(modes[:, None]*x))
    steps = math.ceil(end/(.16*dx**2))
    dt = end/steps
    offsets = lattice_offsets(dx, 1.3*dx)
    factor = lattice_diffusion_factor_2d(1.3, dx)
    walls = (1., 0.)
    incoming = roots.new_zeros(2)
    powers = []
    balance = 0.
    for field, midpoint, wall in midpoint_steps(initial, offsets, dx, walls, steps, dt, factor):
        cut = stencil_x_face_power_2d(midpoint, offsets, dx, face, walls)/factor
        powers.append(cut)
        incoming += dt*(wall.sum(dim=1)/factor + torch.stack((-cut, cut)))
        change = (field-initial)*dx**2
        stored = torch.stack((change[:, :face].sum(), change[:, face:].sum()))
        balance = max(balance, (stored-incoming).abs().max().item())
    power = torch.stack(powers)
    crossings = torch.nonzero((power[:-1] > 0) != (power[1:] > 0)).flatten()
    assert len(crossings) == 2 and power[0] > 0 and power[-1] > 0
    observed = dt*(crossings.to(power)+.5-power[crossings]/(power[crossings+1]-power[crossings]))
    i, j = (crossings+1).tolist()
    heats = dt*torch.stack((power[:i].sum(), power[i:j].sum(), power[j:].sum()))
    times = torch.cat((roots.new_zeros(1), roots, roots.new_tensor([end])))
    primitive = times + torch.expm1(-times[:, None]*modes**2) @ (coefficients/modes**2)
    reference = primitive.diff()
    return dict(n=n, steps=steps, reversal_times_s=observed.tolist(), analytic_reversal_times_s=roots.tolist(),
                signed_lobe_heat_J=heats.tolist(), analytic_signed_lobe_heat_J=reference.tolist(),
                reversal_error_s=(observed-roots).abs().max().item(),
                directional_error_J=(heats-reference).abs().max().item(), subdomain_balance_J=balance)


if __name__ == "__main__":
    runs = [measure(n) for n in (16, 32, 64, 128)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for key in ("reversal_error_s", "directional_error_J"):
        assert all(b[key] < a[key]/3.5 for a, b in zip(runs, runs[1:]))
    assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
