"""Probe: wellbalanced moment acceleration for the dam break initial state."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import torch
from tensorsph.dam_break import DamBreakConfig, make_column
from tensorsph.droplet_impact import wall_lattice, wall_mass, cell_linked_pairs, drop_wall_wall_pairs
from tensorsph.wellbalanced import pressure_acceleration, WellBalancedOptions

g = 9.81
h0 = 1.0
L = 10.0
dx = 0.1

cfg = DamBreakConfig(
    dx=dx, column_width=L, column_height=h0,
    tank_height=h0 + 0.5, pool_width=L + 2*2*math.sqrt(g*h0)*0.5,
    pool_depth=h0 + 0.5, sound_speed=10.0*math.sqrt(g*h0), max_courant=0.3,
    device="cpu", wall_friction=0.0, hydrostatic_init=False,
)
device = torch.device("cpu")
pos, mass = make_column(cfg, device)
wall = wall_lattice(cfg, device, top=cfg.tank_top())
n = pos.shape[0]
pairs = cell_linked_pairs(torch.cat((pos, wall), dim=0), 2.0*cfg.h_factor*dx)
pairs = drop_wall_wall_pairs(pairs, n)

state = {
    "config": cfg,
    "pos": pos,
    "wall": wall,
    "pairs": pairs,
    "m_unit": float(mass[0]),
    "n_fluid": n,
    "n_wall": wall.shape[0],
}

# uniform mass (hydrostatic_init=False)
for formulation in ("symmetric", "moment"):
    try:
        diag = pressure_acceleration(state, cfg, mass, WellBalancedOptions(formulation=formulation))
        a = diag["acceleration"]
        ax = a[:, 0]
        print(f"{formulation}: max|a|/g={(a.norm(dim=1)/g).max():.3f}, "
              f"max|ax|/g={(ax.abs()/g).max():.3f}, "
              f"front ax={(ax[pos[:,0].argmax()]/g):.3f}")
    except Exception as e:
        print(f"{formulation}: error {type(e).__name__}: {e}")

# hydrostatic mass
from tensorsph.droplet_impact import hydrostatic_density, lattice_mass_unit
m_unit = lattice_mass_unit(cfg)
m_hydro = hydrostatic_density(pos[:, 1], cfg, surface=cfg.column_height) * (m_unit / cfg.rho0)
for formulation in ("symmetric", "moment"):
    try:
        diag = pressure_acceleration(state, cfg, m_hydro, WellBalancedOptions(formulation=formulation))
        a = diag["acceleration"]
        ax = a[:, 0]
        print(f"hydro {formulation}: max|a|/g={(a.norm(dim=1)/g).max():.3f}, "
              f"max|ax|/g={(ax.abs()/g).max():.3f}, "
              f"front ax={(ax[pos[:,0].argmax()]/g):.3f}")
    except Exception as e:
        print(f"hydro {formulation}: error {type(e).__name__}: {e}")
