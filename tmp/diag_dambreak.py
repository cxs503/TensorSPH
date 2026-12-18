"""Diagnostic: initial pressure/acceleration fields + front evolution for the
3-D dam break.  Runs the a/dx=10 case and prints the state at t=0 and a few
early times, plus the front trajectory."""
import sys, os, math, time
sys.path.insert(0, "/root/tp-agent/work/m32746/src")
import torch
from tensorsph.dam_break_3d import (
    DamBreak3DConfig, run_case, make_column_3d, wall_lattice_3d, rhs_3d,
    front_position_3d, _mass_3d,
)
from tensorsph.neighbor_search import PairListCache, cell_linked_pairs

a = 0.2; H = 0.4; depth = 0.2
a_over_dx = 10
dx = a / a_over_dx
h = 1.3 * dx

cfg = DamBreak3DConfig(
    dx=dx, tank_height=0.5, tank_depth=depth,
    column_width=a, column_depth=depth, column_height=H,
    pool_width=2.5, pool_depth=0.5,
    sound_speed=25.0, rho0=1000.0, gamma=7.0, gravity=9.81,
    h_factor=1.3, viscosity=0.001, wall_layers=3, device="cpu",
    hydrostatic_init=True, density_calibration=True,
)
cfg.dt = cfg.dt_from_courant()
cfg.steps = int(math.ceil(0.15 / cfg.dt))
cfg.output_every = max(1, cfg.steps // 200)

device = torch.device("cpu")
positions, mass = make_column_3d(cfg, device, seed=12345)
wall = wall_lattice_3d(cfg, device)
n = positions.shape[0]
print(f"n_fluid={n} n_wall={wall.shape[0]} dx={dx} h={h} dt={cfg.dt:.3e}")

# ---- t=0 fields ----
pairs = cell_linked_pairs(torch.cat((positions, wall), 0), 2*h)
rho, pressure, acc = rhs_3d(positions, torch.zeros_like(positions), mass, cfg,
                            pairs=pairs, wall=wall)
print("\n=== t=0 fields ===")
print(f"density: min={rho.min():.2f} max={rho.max():.2f} mean={rho.mean():.2f} (rho0=1000)")
print(f"pressure: min={pressure.min():.2f} max={pressure.max():.2f} mean={pressure.mean():.2f} Pa")
face = positions[:,0] > 0.18
print(f"right-face particles (x>0.18): {face.sum().item()}")
print(f"  face density: min={rho[face].min():.2f} max={rho[face].max():.2f} mean={rho[face].mean():.2f}")
print(f"  face pressure: min={pressure[face].min():.2f} max={pressure[face].max():.2f} mean={pressure[face].mean():.2f}")
interior = positions[:,0] < 0.15
print(f"interior particles (x<0.15): {interior.sum().item()}")
print(f"  interior density: min={rho[interior].min():.2f} max={rho[interior].max():.2f} mean={rho[interior].mean():.2f}")
print(f"  interior pressure: min={pressure[interior].min():.2f} max={pressure[interior].max():.2f} mean={pressure[interior].mean():.2f}")
print(f"  face x-accel: min={acc[face,0].min():.2f} max={acc[face,0].max():.2f} mean={acc[face,0].mean():.2f} m/s^2")
print(f"  interior x-accel: min={acc[interior,0].min():.2f} max={acc[interior,0].max():.2f} mean={acc[interior,0].mean():.2f} m/s^2")
print(f"\nhydrostatic p at bottom = {1000*9.81*0.4:.1f} Pa; at top = 0 Pa")
print(f"expected initial x-accel at bottom face ~ p_hydro/dx = {1000*9.81*0.4/dx:.0f} m/s^2")

# ---- front evolution ----
print("\n=== front evolution (first 40 outputs) ===")
t0 = time.time()
run = run_case(cfg, seed=12345)
wall_s = time.time() - t0
tau, za = run.dimensionless(cfg)
print(f"wall={wall_s:.1f}s")
for k in range(0, len(tau), max(1, len(tau)//40)):
    t = tau[k]/math.sqrt(2*9.81/a)
    print(f"  t={t:.4f} tau={tau[k]:.3f} Z/a={za[k]:.4f}  (Ritter 2D: {2*tau[k]:.3f})")
for tq in [0.452, 0.904, 1.356]:
    i = 0
    while i < len(tau)-1 and tau[i+1] < tq: i += 1
    if i < len(tau)-1:
        w = (tq-tau[i])/(tau[i+1]-tau[i])
        zq = za[i] + w*(za[i+1]-za[i])
    else:
        zq = za[-1]
    ref = 0.45 if abs(tq-0.452)<0.01 else (0.95 if abs(tq-0.904)<0.01 else 1.45)
    print(f"  Z/a(tau={tq}) = {zq:.4f}  (bundled ref: {ref})")
