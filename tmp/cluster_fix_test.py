"""Cluster config test: surface-pressure closure variants for the 3-D dam break.

Runs a/dx=10, t_end=0.15 (covers tau=1.356) under several SPC configurations
and writes results to tmp/cluster_fix_test.json.  Each config is ~100-150s.
"""
import sys, math, time, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from tensorsph.dam_break_3d import DamBreak3DConfig, run_case

a = 0.2; H = 0.4; depth = 0.2
dx = a / 10

CONFIGS = {
    "spc_t10": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.0},
    "spc_t10_l1": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.0,
                   "surface_pressure_layers": 1},
    "spc_t101_l1": {"surface_pressure_closure": True, "surface_pressure_threshold": 1.01,
                    "surface_pressure_layers": 1},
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
    cfg.steps = int(math.ceil(0.15 / cfg.dt))
    cfg.output_every = max(1, cfg.steps // 200)
    return cfg

def za_at(tau, za, tq):
    i = 0
    while i < len(tau)-1 and tau[i+1] < tq: i += 1
    if i < len(tau)-1:
        w = (tq-tau[i])/(tau[i+1]-tau[i])
        return za[i] + w*(za[i+1]-za[i])
    return za[-1]

refs = {0.452: 0.45, 0.904: 0.95, 1.356: 1.45}
out = {}
for name, over in CONFIGS.items():
    cfg = make_cfg(**over)
    t0 = time.time()
    run = run_case(cfg, seed=12345)
    wall = time.time() - t0
    tau, za = run.dimensionless(cfg)
    got = {f"tau_{tq:.3f}": za_at(tau, za, tq) for tq in refs}
    err = {f"tau_{tq:.3f}": abs(got[f"tau_{tq:.3f}"]-refs[tq])/refs[tq] for tq in refs}
    out[name] = {"got": got, "rel_err": err, "wall": wall,
                 "energy_drift": run.energy_drift, "mass_drift": run.mass_drift,
                 "max_speed": run.max_speed}
    print(f"[{name}] wall={wall:.0f}s E_drift={run.energy_drift:.4f} "
          f"Z/a(0.904)={got['tau_0.904']:.4f} (ref .95, err {err['tau_0.904']*100:.1f}%)",
          flush=True)
    print(f"    Z/a: 0.452={got['tau_0.452']:.4f} 0.904={got['tau_0.904']:.4f} "
          f"1.356={got['tau_1.356']:.4f}", flush=True)

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cluster_fix_test.json"), "w"), indent=2)
print("DONE", flush=True)
