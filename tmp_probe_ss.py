"""Probe: sound speed ratio effect on Ritter dam break front."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, run_case
from tensorsph.ritter import wave_speed, front_x, particle_depth

g = 9.81
h0 = 1.0
L = 10.0
c0 = wave_speed(h0, g)
t_end = 0.5

for ss_ratio in (10.0, 20.0, 40.0):
    for h_over_dx in (10,):
        dx = h0 / h_over_dx
        sound = ss_ratio * c0
        cfg = DamBreakConfig(
            dx=dx, column_width=L, column_height=h0,
            tank_height=h0 + 0.5, pool_width=L + 2*2*c0*t_end,
            pool_depth=h0 + 0.5, sound_speed=sound, max_courant=0.3,
            device="cpu", wall_friction=0.0, hydrostatic_init=False,
        )
        cfg.dt = cfg.dt_from_courant()
        cfg.steps = int(math.ceil(t_end / cfg.dt))
        cfg.output_every = max(1, int(0.01 / cfg.dt))
        t0 = time.time()
        run = run_case(cfg, snapshot_times=[t_end])
        dt = time.time() - t0
        pos = run.snapshots[-1][1]
        front = float(pos[:, 0].max())
        bin_w = 2*dx
        xc, dep = particle_depth(pos, dx, bin_w, lo=L-0.5, hi=L+0.5)
        idx = torch.argmin(torch.abs(xc - L))
        d_dam = dep[idx].item()
        print(f"ss_ratio={ss_ratio} h/dx={h_over_dx} dx={dx:.4f} steps={run.steps_taken} "
              f"t={run.simulated_time:.3f}s wall={dt:.1f}s")
        print(f"  front={front:.3f} (rel dam {front-L:.3f}, Ritter {2*c0*t_end:.3f}) "
              f"err={(front-L-2*c0*t_end)/(2*c0*t_end)*100:.1f}%")
        print(f"  depth@dam(count)={d_dam:.3f} (Ritter {4/9*h0:.3f}) "
              f"err={(d_dam-4/9*h0)/(4/9*h0)*100:.1f}%")
        print(f"  max_speed={run.max_speed:.3f} m/s, max_compression={run.max_density_compression*100:.2f}%")
