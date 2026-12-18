"""Probe: SPH-SHALLOW-WATER-RITTER front error vs time (longer run)."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import wave_speed, front_x

g = 9.81
h0 = 1.0
L = 10.0
c0 = wave_speed(h0, g)
t_end = 3.0
dx = 0.1

cfg = DamBreakConfig(
    dx=dx, column_width=L, column_height=h0,
    tank_height=h0 + 0.5, pool_width=L + 2*2*c0*t_end,
    pool_depth=h0 + 0.5, sound_speed=10.0*c0, max_courant=0.3,
    device="cpu", wall_friction=0.0, hydrostatic_init=False,
)
cfg.dt = cfg.dt_from_courant()
cfg.steps = int(math.ceil(t_end / cfg.dt))
cfg.output_every = max(1, int(0.01 / cfg.dt))
t0 = time.time()
run = run_case(cfg)
print(f"wall={time.time()-t0:.1f}s steps={run.steps_taken} t={run.simulated_time:.3f}")
print("front trajectory:")
for t, z in zip(run.times, run.front):
    if t <= 0: continue
    z_ref = front_x(t, h0, dam_x=L)
    err = (z - z_ref) / z_ref * 100
    print(f"  t={t:.3f} x={z:.3f} rel={z-L:.3f} ritter={z_ref-L:.3f} err={err:.1f}%")
