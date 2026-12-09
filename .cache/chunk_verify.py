import sys, torch
sys.path.insert(0, 'src'); sys.path.insert(0, 'benchmarks/SPH-BURGERS-1D-VISCOUS')
import numpy as np
from tensorsph.wcsph.solver import WCSPHConfig, Solver
U, nu, rho0, c0, H, L, dx = 1.0, 0.01, 1000.0, 1e-6, 0.05, 0.4, 0.005
def build():
    cfg = WCSPHConfig(dim=2, dx=dx, h_factor=0.7, kernel='quintic', rho0=rho0, c0=c0, gamma=7.0, alpha_av=0.0, beta_av=0.0, viscosity=nu, gravity=0.0, cfl=0.25, boundary='none', density_calibration=True)
    xs = torch.arange(-L/2+dx/2, L/2, dx); ys = torch.arange(-H/2+dx/2, H/2, dx)
    gx, gy = torch.meshgrid(xs, ys, indexing='xy')
    pos = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1).double()
    vel = torch.zeros_like(pos); vel[:,0] = torch.tensor(-U*np.tanh(U*pos[:,0].numpy()/(2*nu)), dtype=torch.float64)
    mass = torch.full((pos.shape[0],), rho0*dx*dx, dtype=torch.float64)
    return Solver(cfg, pos, vel, mass, periodic_box=(-L/2, L/2, -H/2, H/2))
s1 = build()
for _ in range(800): s1.step()
s2 = build()
for _ in range(400): s2.step()
torch.save(s2, '.cache/chunk_test.pt')
del s2
s2 = torch.load('.cache/chunk_test.pt', weights_only=False)
for _ in range(400): s2.step()
print('continuous t=', s1.state.time, 'steps=', s1.state.steps, flush=True)
print('chunked    t=', s2.state.time, 'steps=', s2.state.steps, flush=True)
print('pos bit-identical:', torch.equal(s1.state.pos, s2.state.pos), flush=True)
print('vel bit-identical:', torch.equal(s1.state.vel, s2.state.vel), flush=True)
print('rho bit-identical:', torch.equal(s1.state.rho, s2.state.rho), flush=True)
