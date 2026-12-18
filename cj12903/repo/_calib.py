import sys, time, math
sys.path.insert(0, "src")
from tensorsph.compressible.sedov2d import Sedov2DConfig, run_sedov2d

# quick calibration: n=10000, short t_end
n = 10000
cfg = Sedov2DConfig(n_particles=n, t_end=0.1, max_steps=20000)
print("n=", n, "dx=", cfg.dx, "h=", cfg.h, "support=", cfg.support, flush=True)
t0 = time.time()
res = run_sedov2d(cfg, output_times=[0.1])
wall = time.time() - t0
print("steps=", res["steps"], "wall=", round(wall, 2), "s", flush=True)
print("per_step=", round(wall / max(res["steps"], 1), 4), "s", flush=True)
print("energy_rel_change=", res["energy_rel_change"], flush=True)
