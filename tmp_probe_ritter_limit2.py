"""Probe: ritter_limit case (H=0.1, a=1) front at early times, coarse dx."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import wave_speed, front_x

g = 9.81
H = 0.1
a = 1.0
dx = 0.02   # H/dx = 5
c0 = wave_speed(H, g)
t_valid = a / c0
span = 0.8 * t_valid
tank_width = a + 2.0 * c0 * span + 6.0 * dx

cfg = DamBreakConfig(
    dx=dx, pool_width=tank_width, pool_depth=H,
    column_width=a, column_height=H, tank_height=1.5*H,
    sound_speed=20.0*c0, viscosity=0.0, hydrostatic_init=False,
    wall_friction=0.0, device="cpu", output_every=5,
)
cfg.dt = cfg.dt_from_courant()
cfg.steps = int(math.ceil(span / cfg.dt)) + 1
print(f"c0={c0:.3f} t_valid={t_valid:.3f} span={span:.3f} dt={cfg.dt:.2e} steps={cfg.steps}")
t0 = time.time()
run = run_case(cfg)
print(f"wall={time.time()-t0:.1f}s steps={run.steps_taken} t={run.simulated_time:.3f}")
print("front trajectory (t, x, rel_dam, ritter, err%):")
for t, z in zip(run.times, run.front):
    if t <= 0: continue
    z_ref = front_x(t, H, dam_x=a)
    err = (z - z_ref) / z_ref * 100
    print(f"  t={t:.4f} x={z:.4f} rel={z-a:.4f} ritter={z_ref-a:.4f} err={err:.1f}%")
