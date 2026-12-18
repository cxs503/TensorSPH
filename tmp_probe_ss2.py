"""Probe: sound speed ratio effect on Ritter front at t=1.0 (h/dx=10)."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import wave_speed, front_x

g = 9.81
h0 = 1.0
L = 10.0
c0 = wave_speed(h0, g)
t_end = 1.5
dx = 0.1

for ss_ratio in (10.0, 20.0, 40.0):
    cfg = DamBreakConfig(
        dx=dx, column_width=L, column_height=h0,
        tank_height=h0 + 0.5, pool_width=L + 2*2*c0*t_end,
        pool_depth=h0 + 0.5, sound_speed=ss_ratio*c0, max_courant=0.3,
        device="cpu", wall_friction=0.0, hydrostatic_init=False,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(math.ceil(t_end / cfg.dt))
    cfg.output_every = max(1, int(0.01 / cfg.dt))
    t0 = time.time()
    run = run_case(cfg)
    dt = time.time() - t0
    # front at t=1.0 via interpolation
    f1 = None
    for t, z in zip(run.times, run.front):
        if t >= 1.0:
            f1 = z
            break
    print(f"ss_ratio={ss_ratio}: steps={run.steps_taken} t={run.simulated_time:.3f}s wall={dt:.1f}s")
    print(f"  front@1.0={f1:.3f} (rel {f1-L:.3f}, Ritter {2*c0*1:.3f}) "
          f"err={(f1-L-2*c0)/(2*c0)*100:.1f}%")
    print(f"  max_speed={run.max_speed:.3f} m/s, max_compression={run.max_density_compression*100:.2f}%")
