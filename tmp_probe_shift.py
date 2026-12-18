"""Probe: particle shifting / TVC effect on Ritter dam break front."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import wave_speed, front_x

g = 9.81
h0 = 1.0
L = 10.0
c0 = wave_speed(h0, g)
t_end = 0.5
dx = 0.1

variants = [
    ("base", dict()),
    ("shift", dict(shift_every=5, shift_strength=1.0)),
    ("tvc", dict(tvc_every=5)),
    ("shift+tvc", dict(shift_every=5, tvc_every=5)),
]

for name, extra in variants:
    cfg = DamBreakConfig(
        dx=dx, column_width=L, column_height=h0,
        tank_height=h0 + 0.5, pool_width=L + 2*2*c0*t_end,
        pool_depth=h0 + 0.5, sound_speed=10.0*c0, max_courant=0.3,
        device="cpu", wall_friction=0.0, hydrostatic_init=False,
        **extra,
    )
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(math.ceil(t_end / cfg.dt))
    cfg.output_every = max(1, int(0.01 / cfg.dt))
    t0 = time.time()
    run = run_case(cfg)
    dt = time.time() - t0
    front = float(run.final_positions[:, 0].max())
    print(f"{name}: steps={run.steps_taken} t={run.simulated_time:.3f}s wall={dt:.1f}s")
    print(f"  front={front:.3f} (rel {front-L:.3f}, Ritter {2*c0*t_end:.3f}) "
          f"err={(front-L-2*c0*t_end)/(2*c0*t_end)*100:.1f}%")
    print(f"  max_speed={run.max_speed:.3f} m/s, max_tvc_shift={run.max_tvc_shift:.4f}")
