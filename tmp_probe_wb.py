"""Probe: compare droplet_impact.rhs vs wellbalanced moment acceleration for dam break."""
import sys, os, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, make_column
from tensorsph.droplet_impact import wall_lattice, rhs
from tensorsph.wellbalanced import pressure_acceleration, WellBalancedOptions

g = 9.81
h0 = 1.0
L = 10.0
dx = 0.1
t_end = 0.5

cfg = DamBreakConfig(
    dx=dx, column_width=L, column_height=h0,
    tank_height=h0 + 0.5, pool_width=L + 2*2*math.sqrt(g)*t_end,
    pool_depth=h0 + 0.5, sound_speed=10.0*math.sqrt(g*h0), max_courant=0.3,
    device="cpu", wall_friction=0.0, hydrostatic_init=False,
)
device = torch.device("cpu")
pos, mass = make_column(cfg, device)
wall = wall_lattice(cfg, device, top=cfg.tank_top())
vel = torch.zeros_like(pos)
h = cfg.h_factor * cfg.dx

# droplet_impact rhs
density, _, acc = rhs(pos, vel, mass, cfg, pairs=None, wall=wall, dt=cfg.dt)
print(f"droplet_impact rhs: max|a|/g = {(acc.norm(dim=1)/g).max():.3f}")
print(f"  front particle acc: {acc[pos[:,0].argmax()]:.3f}")

# wellbalanced moment
# build a state-like object
class State:
    pass
st = State()
st.pos = pos
st.vel = vel
st.mass = mass
st.n_fluid = pos.shape[0]
st.n_wall = wall.shape[0]
st.h = h
st.dx = dx
st.cfg = cfg
opts = WellBalancedOptions(formulation="moment")
try:
    diag = pressure_acceleration(st, cfg, mass, options=opts)
    a_wb = diag["acceleration"]
    print(f"wellbalanced moment: max|a|/g = {(a_wb.norm(dim=1)/g).max():.3f}")
    print(f"  front particle acc: {a_wb[pos[:,0].argmax()]:.3f}")
except Exception as e:
    print(f"wellbalanced error: {e}")
