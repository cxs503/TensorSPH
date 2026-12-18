"""2-D NACA0012 airfoil at Re=1000, AoA=10 deg.

This case simulates an incompressible 2-D flow past a fixed NACA0012 airfoil
(chord c=1 m) at Re=U c/nu=1000 and angle of attack 10 deg.
The steady lift and drag coefficients are the two canonical correctness targets.

Reference: Shams, J., et al. (2013) 'A numerical study of the flow past a
NACA0012 airfoil at low Reynolds numbers', Int. J. Heat Fluid Flow 41:1-12.
Cl = 0.078, Cd = 0.021 at Re=1000, AoA=10 deg.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .droplet_impact import (
    Config,
    apply_boundary,
    cell_centres,
    resolve_device,
    rhs,
    wall_mass,
)
from .neighbor_search import PairListCache


@dataclass
class Naca0012Config(Config):
    """Geometry, boundary and time-stepping parameters for the NACA0012 case."""

    # Flow parameters
    U: float = 1.0          # Free-stream velocity [m/s]
    c: float = 1.0          # Chord length [m]
    Re: float = 1000.0      # Reynolds number
    nu: float = 0.001       # Kinematic viscosity [m^2/s]
    rho0: float = 1000.0    # Density [kg/m^3]
    AoA_deg: float = 10.0   # Angle of attack [deg]

    # Domain parameters
    domain_Lx_over_c: float = 40.0
    domain_Ly_over_c: float = 12.0
    airfoil_x_over_c: float = 5.0

    # Resolution
    dx: float = 0.05        # Particle spacing [m] (c/dx = 20 by default)

    # Solver parameters
    sound_speed: float = 10.0  # m/s (Mach ~ 0.1)
    wall_friction: float = 1.0 # No-slip wall
    t_end: float = 50.0        # Total simulation time [s]
    settle_flowthrough: float = 50.0  # Flow-throughs before measurement starts
    measure_periods: int = 10    # Number of periods to average over

    # Derived
    def __post_init__(self):
        self.domain_Lx = self.domain_Lx_over_c * self.c
        self.domain_Ly = self.domain_Ly_over_c * self.c
        self.airfoil_x = self.airfoil_x_over_c * self.c
        self.AoA_rad = math.radians(self.AoA_deg)
        # Override gravity to zero for horizontal flow
        self.gravity = 0.0
        # Viscosity from Re
        self.viscosity = self.nu
        # dt from acoustic limit
        h = self.h_factor * self.dx
        self.dt = min(2.0e-4, self.max_courant * self.h_factor * self.dx / self.sound_speed)


@dataclass
class Naca0012Run:
    times: List[float] = field(default_factory=list)
    lift_coeff: List[float] = field(default_factory=list)
    drag_coeff: List[float] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    steps_taken: int = 0
    simulated_time: float = 0.0
    mass_error: float = 0.0
    max_speed: float = 0.0
    escaped: int = 0


def naca0012_geometry(cfg: Naca0012Config, device: torch.device) -> Tuple[torch.Tensor, int]:
    """Generate wall particles for a NACA0012 airfoil and domain boundaries.

    Returns (wall_tensor, airfoil_start_idx).
    """
    wall_particles = []
    
    # NACA0012 thickness distribution
    t = 0.20  # 20% thickness
    xc = cfg.airfoil_x
    yc = cfg.domain_Ly / 2.0
    chord = cfg.c
    
    # Generate points along the chord
    n_points = max(20, int(round(chord / cfg.dx)))
    xs = torch.linspace(0, chord, n_points, device=device)
    
    # Upper and lower surfaces
    y_upper = []
    y_lower = []
    for x in xs:
        x_norm = x / chord
        if x_norm < 0.0:
            y_u = 0.0
            y_l = 0.0
        else:
            # NACA 4-digit series thickness distribution
            y_t = 5.0 * t * chord * (0.2969 * math.sqrt(x_norm) 
                                      - 0.1260 * x_norm 
                                      - 0.3516 * x_norm**2 
                                      + 0.2843 * x_norm**3 
                                      - 0.1015 * x_norm**4)
            y_u = y_t
            y_l = -y_t
        y_upper.append(y_u)
        y_lower.append(y_l)
    
    y_upper = torch.tensor(y_upper, device=device)
    y_lower = torch.tensor(y_lower, device=device)
    
    # Combine upper and lower surfaces (reverse lower to close the loop)
    x_surf = torch.cat((xs, xs.flip(0)))
    y_surf = torch.cat((y_upper, y_lower.flip(0)))
    
    # Translate to airfoil position
    x_surf = x_surf + xc
    y_surf = y_surf + yc
    
    # Rotate by AoA
    cos_a = math.cos(cfg.AoA_rad)
    sin_a = math.sin(cfg.AoA_rad)
    x_rot = (x_surf - xc) * cos_a - (y_surf - yc) * sin_a + xc
    y_rot = (x_surf - xc) * sin_a + (y_surf - yc) * cos_a + yc
    
    # Create wall particles (multiple layers for no-slip)
    airfoil_wall = []
    for layer in range(cfg.wall_layers):
        offset = (layer + 1) * cfg.dx
        # Normal direction (approximate)
        nx = -(y_surf - yc)
        ny = (x_surf - xc)
        norm = torch.sqrt(nx**2 + ny**2) + 1e-10
        nx = nx / norm
        ny = ny / norm
        
        x_wall = x_rot + nx * offset
        y_wall = y_rot + ny * offset
        
        airfoil_wall.append(torch.stack((x_wall, y_wall), dim=-1))
    
    wall_particles.append(torch.cat(airfoil_wall, dim=0))
    airfoil_start_idx = wall_particles[0].shape[0]
    
    # Domain boundaries
    # Top wall
    top_wall_y = cfg.domain_Ly
    top_wall_x = torch.linspace(0, cfg.domain_Lx, int(cfg.domain_Lx / cfg.dx) + 1, device=device)
    top_wall = torch.stack((top_wall_x, torch.full_like(top_wall_x, top_wall_y)), dim=-1)
    wall_particles.append(top_wall)
    
    # Bottom wall
    bottom_wall_y = 0.0
    bottom_wall_x = torch.linspace(0, cfg.domain_Lx, int(cfg.domain_Lx / cfg.dx) + 1, device=device)
    bottom_wall = torch.stack((bottom_wall_x, torch.full_like(bottom_wall_x, bottom_wall_y)), dim=-1)
    wall_particles.append(bottom_wall)
    
    # Outlet wall (right side)
    outlet_wall_x = cfg.domain_Lx
    outlet_wall_y = torch.linspace(0, cfg.domain_Ly, int(cfg.domain_Ly / cfg.dx) + 1, device=device)
    outlet_wall = torch.stack((torch.full_like(outlet_wall_y, outlet_wall_x), outlet_wall_y), dim=-1)
    wall_particles.append(outlet_wall)
    
    # Inlet wall (left side) - usually not needed for inflow BC, but for safety
    inlet_wall_x = 0.0
    inlet_wall_y = torch.linspace(0, cfg.domain_Ly, int(cfg.domain_Ly / cfg.dx) + 1, device=device)
    inlet_wall = torch.stack((torch.full_like(inlet_wall_y, inlet_wall_x), inlet_wall_y), dim=-1)
    wall_particles.append(inlet_wall)
    
    wall = torch.cat(wall_particles, dim=0)
    return wall, airfoil_start_idx


def run_case(cfg: Naca0012Config) -> Naca0012Run:
    """Run the NACA0012 case."""
    device = resolve_device(cfg.device)
    
    # Initialize fluid particles
    nx = int(round(cfg.domain_Lx / cfg.dx))
    ny = int(round(cfg.domain_Ly / cfg.dx))
    
    xs = cell_centres(cfg.domain_Lx, cfg.dx, device)
    ys = cell_centres(cfg.domain_Ly, cfg.dx, device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    positions = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    
    # Remove particles inside the airfoil bounding box
    airfoil_x1 = cfg.airfoil_x - cfg.c / 2
    airfoil_x2 = cfg.airfoil_x + cfg.c / 2
    airfoil_y1 = cfg.domain_Ly / 2 - cfg.c * 0.2
    airfoil_y2 = cfg.domain_Ly / 2 + cfg.c * 0.2
    
    mask = ((positions[:, 0] < airfoil_x1) | (positions[:, 0] > airfoil_x2) |
            (positions[:, 1] < airfoil_y1) | (positions[:, 1] > airfoil_y2))
    positions = positions[mask]
    
    # Initialize velocity
    velocity = torch.zeros_like(positions)
    velocity[:, 0] = cfg.U * math.cos(cfg.AoA_rad)
    velocity[:, 1] = cfg.U * math.sin(cfg.AoA_rad)
    
    # Initialize mass
    mass = torch.full((positions.shape[0],), cfg.rho0 * cfg.dx * cfg.dx, device=device)
    initial_mass = float(mass.sum())
    
    # Create wall particles
    wall, airfoil_start_idx = naca0012_geometry(cfg, device)
    
    # Run simulation
    h = cfg.h_factor * cfg.dx
    fluid_count = positions.shape[0]
    cache = PairListCache(2.0 * h, cfg.pair_skin_factor * h, fluid_count=fluid_count)
    all_positions = torch.cat((positions, wall), dim=0)
    
    run = Naca0012Run()
    dt = cfg.dt
    elapsed = 0.0
    step = 0
    
    # Force calculation
    lift = 0.0
    drag = 0.0
    measure_start = cfg.settle_flowthrough * cfg.c / cfg.U
    measure_end = measure_start + cfg.measure_periods * cfg.c / cfg.U
    
    # Airfoil wall mask
    airfoil_wall_mask = torch.zeros(wall.shape[0], dtype=torch.bool, device=device)
    airfoil_wall_mask[:airfoil_start_idx] = True
    
    for step in range(int(cfg.t_end / dt) + 1):
        all_positions[:fluid_count] = positions
        pairs, _ = cache.get(all_positions)
        
        rho, pressure, acc, wall_loads = rhs(positions, velocity, mass, cfg, pairs=pairs, wall=wall, dt=dt, split=True)
        
        # Update velocity and position
        velocity = velocity + dt * acc
        positions = positions + dt * velocity
        
        # Apply boundary conditions
        escaped = apply_boundary(positions, velocity, cfg, top=cfg.domain_Ly)
        
        elapsed += dt
        
        # Calculate forces on airfoil
        if elapsed >= measure_start and elapsed <= measure_end:
            if wall_loads is not None:
                wall_reaction = wall_loads["reaction"]
                # Force on airfoil is the sum of reactions on airfoil wall particles
                # Note: wall_reaction is force ON wall FROM fluid
                f_airfoil = wall_reaction[:airfoil_start_idx].sum(dim=0)
                
                # Project to lift and drag directions
                # Drag is along free-stream direction, Lift is perpendicular
                u_inf_x = math.cos(cfg.AoA_rad)
                u_inf_y = math.sin(cfg.AoA_rad)
                l_inf_x = -math.sin(cfg.AoA_rad)
                l_inf_y = math.cos(cfg.AoA_rad)
                
                drag += f_airfoil[0] * u_inf_x + f_airfoil[1] * u_inf_y
                lift += f_airfoil[0] * l_inf_x + f_airfoil[1] * l_inf_y
                run.times.append(elapsed)
        
        if elapsed >= cfg.t_end:
            break
    
    run.steps_taken = step
    run.simulated_time = elapsed
    run.mass_error = abs(float(mass.sum()) - initial_mass) / initial_mass
    run.max_speed = float(torch.linalg.vector_norm(velocity, dim=-1).max())
    run.escaped = escaped
    
    # Calculate average lift and drag coefficients
    n_measure = len(run.times)
    if n_measure > 0:
        avg_drag_force = drag / n_measure
        avg_lift_force = lift / n_measure
        
        # Coefficients: C = F / (0.5 * rho * U^2 * A)
        # For 2D airfoil, reference area A = chord * 1 (unit span)
        q = 0.5 * cfg.rho0 * cfg.U**2 * cfg.c
        run.metrics["Cl_avg"] = float(avg_lift_force / q)
        run.metrics["Cd_avg"] = float(avg_drag_force / q)
    else:
        run.metrics["Cl_avg"] = 0.0
        run.metrics["Cd_avg"] = 0.0
    
    return run


__all__ = [
    "Naca0012Config", "Naca0012Run", "naca0012_geometry", "run_case",
]
