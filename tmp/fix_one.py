"""Run ONE configuration of the 3-D dam break (a/dx=10, t_end=0.15) and print
Z/a at the reference tau points.  Usage: python tmp/fix_one.py <name>"""
import sys, math, time
sys.path.insert(0, "/root/tp-agent/work/m32746/src")
import torch
from tensorsph.dam_break_3d import DamBreak3DConfig, run_case

a = 0.2; H = 0.4; depth = 0.2
dx = a / 10

CONFIGS = {
    "baseline": {},
    "spc": {"surface_pressure_closure": True},
    "spc_all": {"surface_pressure_closure": True, "surface_pressure_donors": "all"},
    "shepard1": {"density_renormalization": True, "density_renormalization_alpha": 1.0},
    "shepard05": {"density_renormalization": True, "density_renormalization_alpha": 0.5},
    "spc_shep05": {"surface_pressure_closure": True,
                   "density_renormalization": True,
                   "density_renormalization_alpha": 0.5},
    "spc_t10": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.0},
    "spc_t101": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.01},
    "spc_t10_l4": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.0, "surface_pressure_layers": 4},
    "spc_t10_l1": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.0, "surface_pressure_layers": 1},
}

def make_cfg(**over):
    cfg = DamBreak3DConfig(
        dx=dx, tank_height=0.5, tank_depth=depth,
        column_width=a, column_depth=depth, column_height=H,
        pool_width=2.5, pool_depth=0.5,
        sound_speed=25.0, rho0=1000.0, gamma=7.0, gravity=9.81,
        h_factor=1.3, viscosity=0.001, wall_layers=3, device="cpu",
        hydrostatic_init=True, density_calibration=True,
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    cfg.dt = cfg.dt_from_courant()
    cfg.steps = int(math.ceil(0.10 / cfg.dt))
    cfg.output_every = max(1, cfg.steps // 200)
    return cfg

def za_at(tau, za, tq):
    i = 0
    while i < len(tau)-1 and tau[i+1] < tq: i += 1
    if i < len(tau)-1:
        w = (tq-tau[i])/(tau[i+1]-tau[i])
        return za[i] + w*(za[i+1]-za[i])
    return za[-1]

name = sys.argv[1]
refs = {0.452: 0.45, 0.904: 0.95, 1.356: 1.45}
cfg = make_cfg(**CONFIGS[name])
t0 = time.time()
run = run_case(cfg, seed=12345)
wall = time.time() - t0
tau, za = run.dimensionless(cfg)
got = {f"tau_{tq:.3f}": za_at(tau, za, tq) for tq in refs}
err = {f"tau_{tq:.3f}": abs(got[f"tau_{tq:.3f}"]-refs[tq])/refs[tq] for tq in refs}
print(f"[{name}] wall={wall:.0f}s E_drift={run.energy_drift:.4f} "
      f"mass_drift={run.mass_drift:.2e} max_speed={run.max_speed:.3f}")
print(f"    Z/a: 0.452={got['tau_0.452']:.4f} (ref .45)  "
      f"0.904={got['tau_0.904']:.4f} (ref .95)  "
      f"1.356={got['tau_1.356']:.4f} (ref 1.45)")
print(f"    rel_err: 0.452={err['tau_0.452']*100:.1f}%  "
      f"0.904={err['tau_0.904']*100:.1f}%  "
      f"1.356={err['tau_1.356']*100:.1f}%")
