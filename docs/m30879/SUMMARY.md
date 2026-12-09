# m30879 — SPH-LID-CAVITY-RE400 (Re=400 lid-driven cavity) R2

## Verdict: FAIL (honest)

The Re=400 lid-driven cavity (Ghia, Ghia & Shin 1982, 129x129 grid) is **not
reproduced** at 48x48 by either solver in this round:

| quantity | ref (Ghia) | got (WCSPH 48x48 t=1) | rel_err |
|---|---|---|---|
| u_min on vertical centreline | -0.32726 | -0.03329 | 0.898 |
| u at geometric centre (y=0.5) | -0.11477 | -0.03296 | 0.713 |
| v_max on horizontal centreline | 0.30203 | 0.01396 | 0.954 |
| v at geometric centre (x=0.5) | 0.05186 | -6.77e768e-05 | 1.001 |

All four exceed the 10% rel_tol; the profile RMS over the interior 0.1-0.9 is
0.20 (u) / 0.32 (v).

## What was done this round

1. **Reproduced the R1 failure** (WCSPH at 48x48: primary vortex ~10x too weak).
2. **Root-caused the ISPH instability** (the complementary projection solver
   `src/tensorsph/isph_cavity.py`):
   - **Sign bug**: the pressure Poisson was solved as `L p = +(rho0/dt) div u*`
     while the graph Laplacian `L` (`_lap_coeffs_cavity`, `coef > 0`)
     approximates `-grad^2`. The sign mismatch makes the projection *double*
     the divergence every step (measured `div_after/div_before ~ 1.05-1.7`
     before the fix).
   - **Fixed**: `L p = -(rho0/dt) div u*` (plus a `U_lid`-based CFL reference
     and a `rel_tol=1e-6` CG that stops before the round-off divergence).
   - **Regression test** `tests/test_isph_cavity_sign.py` pins the corrected
     sign: the projection reduces the divergence of a `sin(2 pi x)` test field
     by ~80% (`div_after/div_before = 0.203`). **Passes**.
3. **Remaining blocker (honest)**: the closed-box ISPH still has a
   divergence-free *null mode* (large-scale/uniform velocity) that the
   projection cannot see (`div = 0`) and the Morris viscosity cannot damp
   (Laplacian of a constant = 0); `u_max` blows up to ~1e7 within ~100 steps
   and particles escape the domain (measured at 16x16).

## Required conditions for a PASS (next round)

- A robust closed-box ISPH that constrains the null mode (e.g. wall-friction /
  velocity-clamp, or a kernel-moment-normalised operator triple that keeps
  `div(grad p) ~ L p` on a disordered cloud), **and** a resolution that
  resolves the Re=400 boundary layer (>= 96x96, ~4.8 dx); or
- A WCSPH variant with reduced numerical diffusion (delta-SPH / sharper kernel)
  at >= 96x96.

The 48x48 grid is the primary resolution limitation: the Re=400 boundary layer
is only ~2.4 dx.
