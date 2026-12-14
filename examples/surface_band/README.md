# Experimental 3-D Eulerian SPH surface band

A fixed 2:1 join below a fine waterline band. The small-amplitude surface
height is linearised about the mean plane. This is a wave response research
path with a spatially distributed displacement source. It cannot resolve
a watertight hull wall, changing wetted area, breaking, foam or propellers.

## Use

From the checkout with the package installed or `PYTHONPATH=src` set, run

```python
import torch
from tensorsph.freesurface.surface_band import surface_response

dx = .25
eta = (.04 * torch.cos(2 * torch.pi * (torch.arange(64) + .5) / 64)).repeat(4, 1)
volume = torch.zeros(12, 4, 64)
frames = surface_response(volume, eta, dx=dx, dt=.0021, steps=200,
                          lower_layers=8, speed=0., sponge=False, save_every=10)
assert frames.shape == (20, 4, 64)
```

Height is in metres with z up. The upper block has 12 layers of 0.25 m
and the lower block 8 layers of 0.50 m. For a uniform control use 28 upper
layers and zero lower layers. For a towed-source test use a smooth fraction
field B in [0,1], fully inside the upper block. The continuity source is
u0 ∂B/∂x where u0 is the signed background flow, ramping to −speed over 4 s.
The source integrates to zero over periodic x. Its width is a modelling
choice. No measured or reference wave elevations enter time stepping.
At z=0 the pressure perturbation is rho0 g eta, and eta_t + u0 eta_x = w.
Two near-surface layers estimate w. Use a symmetric span and a slip floor.
Use a long domain for the optional 8 m relaxation regions at each x end.

This is Eulerian weakly compressible SPH with fixed particle positions.
The implementation evaluates TensorSPH's 3-D Wendland C2 kernel gradient
at h = 0.85 dx, corrects its first moment and uses 18 neighbours. The CPU
benchmark expands these same constant weights into axial and diagonal pairs.
The conservative momentum equation uses the divergence and advective terms.
The pressure variable is p'/(rho0 c). Pressure and velocity diffusion use
delta c dx with delta = 0.02, a numerical parameter rather than physical
turbulence. Both blocks advance with Heun's method at the fine time step.
At each stage coarse ghosts average eight fine particles. Fine ghosts
interpolate linearly in z and bilinearly across the join. The exchange is
not pairwise conservative. Ghost pressure reflects about rho0 g eta.
Linearly continuing w into the top ghost prevents the zero-gradient
assumption from biasing the surface speed. An unregularised sharp moving
source failed the stability guard in a hull run. The Lagrangian WCSPH
rhs_3d, moving walls and hydrostatic column initialisation are unchanged.

## Local verification

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q tests/test_surface_band.py tests/test_periodic_free_surface_3d.py
```

On base `7764ccc` plus this patch, Python 3.12, PyTorch 2.7.1 CPU and
GCC 14.2 on Linux x86-64, 14 tests passed. The C++17 float benchmark in
this directory accepts contiguous arrays through the test harness.
It is compared with the PyTorch implementation on every sample of
160 steps with nonuniform height and displacement, both uniform and
two-level. Maximum absolute height discrepancy was below 4.5e-9 m.
The C++ checks skip when g++ is unavailable.

For 40 mm standing waves, depth 7 m, 10 s and the above two levels,
the 16 and 8 m periods were 3.230848 and 2.279298 s against
3.214358 and 2.263642 s. Peak modal amplitudes during the final
two seconds were about 35.54 and 23.68 mm. Short waves still damp too
quickly. This is a regression test of phase, damping and the grid
interface, with no field validation or GPU measurements. Do not infer
ship-wave accuracy from these periods.
