"""Pressure profile in x at t=0 for the 3-D dam break (a/dx=10)."""
import sys, math
sys.path.insert(0, "/root/tp-agent/work/m32746/src")
import torch
from tensorsph.dam_break_3d import (
    DamBreak3DConfig, make_column_3d, wall_lattice_3d, rhs_3d,
)
from tensorsph.neighbor_search import cell_linked_pairs

a = 0.2; H = 0.4; depth = 0.2
dx = a / 10
h = 1.3 * dx
cfg = DamBreak3DConfig(
    dx=dx, tank_height=0.5, tank_depth=depth,
    column_width=a, column_depth=depth, column_height=H,
    pool_width=2.5, pool_depth=0.5,
    sound_speed=25.0, rho0=1000.0, gamma=7.0, gravity=9.81,
    h_factor=1.3, viscosity=0.001, wall_layers=3, device="cpu",
    hydrostatic_init=True, density_calibration=True,
)
device = torch.device("cpu")
positions, mass = make_column_3d(cfg, device, seed=12345)
wall = wall_lattice_3d(cfg, device)
pairs = cell_linked_pairs(torch.cat((positions, wall), 0), 2*h)
rho, pressure, acc = rhs_3d(positions, torch.zeros_like(positions), mass, cfg,
                            pairs=pairs, wall=wall)

print("x-profile at y~0.01 (bottom row), t=0:")
print(f"{'x':>6} {'y':>6} {'rho':>8} {'p(Pa)':>9} {'ax':>8}  p_hydro")
for xq in [0.01, 0.05, 0.09, 0.13, 0.15, 0.17, 0.19]:
    # find the particle closest to (xq, 0.01, 0.1)
    d = ((positions - torch.tensor([xq, 0.01, 0.1]))**2).sum(-1)
    k = int(d.argmin())
    x, y, z = positions[k].tolist()
    p_hydro = 1000*9.81*(H - y)
    print(f"{x:6.3f} {y:6.3f} {rho[k]:8.2f} {pressure[k]:9.2f} {acc[k,0]:8.2f}  {p_hydro:8.1f}")

print("\nx-profile at y~0.2 (mid row), t=0:")
for xq in [0.01, 0.05, 0.09, 0.13, 0.15, 0.17, 0.19]:
    d = ((positions - torch.tensor([xq, 0.2, 0.1]))**2).sum(-1)
    k = int(d.argmin())
    x, y, z = positions[k].tolist()
    p_hydro = 1000*9.81*(H - y)
    print(f"{x:6.3f} {y:6.3f} {rho[k]:8.2f} {pressure[k]:9.2f} {acc[k,0]:8.2f}  {p_hydro:8.1f}")

print("\nx-profile at y~0.39 (top row), t=0:")
for xq in [0.01, 0.05, 0.09, 0.13, 0.15, 0.17, 0.19]:
    d = ((positions - torch.tensor([xq, 0.39, 0.1]))**2).sum(-1)
    k = int(d.argmin())
    x, y, z = positions[k].tolist()
    p_hydro = 1000*9.81*(H - y)
    print(f"{x:6.3f} {y:6.3f} {rho[k]:8.2f} {pressure[k]:9.2f} {acc[k,0]:8.2f}  {p_hydro:8.1f}")

# Also: what is the density at the interior (x=0.17) vs the face (x=0.19)?
print("\nDensity/pressure at the rightmost two columns (all y):")
for xq in [0.17, 0.19]:
    sel = (positions[:,0] > xq-0.005) & (positions[:,0] < xq+0.005)
    print(f"  x~{xq}: n={sel.sum().item()} rho_mean={rho[sel].mean():.2f} p_mean={pressure[sel].mean():.2f} p_max={pressure[sel].max():.2f}")
