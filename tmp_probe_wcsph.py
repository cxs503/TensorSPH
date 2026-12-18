"""Probe: wcsph solver for the Ritter shallow-water dam break."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.wcsph.cases import DamBreakConfig, dam_break, front_at
from tensorsph.wcsph.solver import sound_speed_for
from tensorsph.ritter import wave_speed, front_x

g = 9.81
h0 = 1.0
L = 10.0
c0 = wave_speed(h0, g)
t_end = 0.5

for h_over_dx in (10,):
    dx = h0 / h_over_dx
    # wcsph DamBreakConfig: column_width, column_height, tank_length, tank_height
    cfg = DamBreakConfig(
        dx=dx,
        column_width=L,
        column_height=h0,
        tank_length=L + 2*2*c0*t_end + 6*dx,
        tank_height=h0 + 0.5,
        c0=10.0*c0,
        t_end=t_end,
        sample_times=(t_end,),
        wall_layers=3,
    )
    t0 = time.time()
    run = dam_break(cfg, dim=2)
    dt = time.time() - t0
    print(f"wcsph h/dx={h_over_dx} dx={dx:.4f} steps={run.steps} t={run.simulated_time:.3f}s wall={dt:.1f}s")
    print(f"  particles={run.particles}, max_speed={run.max_speed:.3f}, max_compression={run.max_compression*100:.2f}%")
    # front at t_end
    f = front_at(run.times, run.front_max, t_end)
    ft = front_at(run.times, run.front_toe, t_end)
    print(f"  front_max={f:.3f} (rel {f-L:.3f}, Ritter {2*c0*t_end:.3f}) err={(f-L-2*c0*t_end)/(2*c0*t_end)*100:.1f}%")
    print(f"  front_toe={ft:.3f} (rel {ft-L:.3f}) err={(ft-L-2*c0*t_end)/(2*c0*t_end)*100:.1f}%")
    # depth profile at t_end
    if t_end in run.profiles:
        prof = run.profiles[t_end]
        # find depth at dam (x=L)
        edges = [0.0, float(cfg.tank_length)]
        bins = cfg.profile_bins
        bw = cfg.tank_length / bins
        idx = int(L / bw)
        print(f"  depth@dam(bin {idx})={prof[idx]:.3f} (Ritter {4/9*h0:.3f})")
