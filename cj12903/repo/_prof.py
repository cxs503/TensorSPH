import sys, time
import numpy as np
sys.path.insert(0, "src")
from scipy.spatial import cKDTree
from tensorsph.compressible import sedov2d as S

cfg = S.Sedov2DConfig(n_particles=10000, t_end=0.1)
x, rho, v, e, m = S._initial_state(cfg)
# advance a few steps so the state is non-trivial
for _ in range(5):
    dt = S._timestep(cfg, rho, v, e)
    drho1, a1, de1, _, _ = S._derivs(x, rho, v, e, m, cfg)
    rho = np.maximum(rho + dt*drho1, 1e-12); v = v + dt*a1; e = np.maximum(e+dt*de1,1e-12); x = x + dt*v

N = len(x)
support = 2.0*cfg.h
# time the pair search
t0=time.time()
for _ in range(10):
    pr = S._pairs_periodic(x, cfg.L, support)
t_pairs = (time.time()-t0)/10
i,j,d,r = pr
print("N=",N,"npairs=",len(i))
print("pairs_periodic per call: %.4f s" % t_pairs)

# time the rest of _derivs (kernel + AV + rates)
t0=time.time()
for _ in range(10):
    S._derivs(x, rho, v, e, m, cfg)
t_full = (time.time()-t0)/10
print("full _derivs per call: %.4f s" % t_full)
print("non-pairs part: %.4f s" % (t_full - t_pairs))
