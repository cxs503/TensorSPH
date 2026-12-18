# BENCH-SPH-VORTEX-RING-3D Round 2 (m33189): Solver Fix + Structural Benchmark Issue

## Headline: FAIL (solver fixed; benchmark definition is structurally inconsistent)

## 1. Case and references
A Lamb-Oseen vortex ring (Gamma=1.0 m2/s, r0=0.01 m, R=0.1 m) in a triply
periodic 1 m cube, nu=0.01 m2/s, t_end=0.5 s. Two targets:
- U_ring = 3.2882 m/s (initial self-induced velocity, Lamb 1932 Sec.103:
  Gamma/(4*pi*R)*(ln(8R/r0)-1/4)).
- r_core(0.5) = 0.14177 m (Oseen 1911: r0*sqrt(1+4*nu*t/r0^2)).
Tolerance: 8% on U_ring.

## 2. What was fixed this round (solver)
Round 1 (m33118) blew up (u_max -> 5.6e9 m/s in 22 steps). The tree already
contained two fixes from m33118 (periodic pair search; adjoint D/G pair). This
round found and fixed the **third** root cause:

**Missing Lagrangian advection.** The `run_arm` loop did viscous step +
projection + Fickian shifting but never moved the particles with the velocity
(`pos += vel*dt` was absent). In a Lagrangian SPH the convective term is
carried by the particle motion; without it the ring has no mechanism to
propagate. Measured: z-centroid frozen at 0.50000 while the axial velocity was
O(1-5) m/s. Fix: added `pos = (pos + vel*dt) % box` after the projection.

**Regression test** (`tests/test_vortex_ring_3d_projection.py::
test_ring_propagates_with_advection`): fails without the fix (z-centroid frozen
0.50000 -> 0.50000), passes with it. All 5 tests in the file pass.

With all three fixes the simulation is **stable** and the ring **propagates**
(measured dz=0.043 over t=0.01 at L/dx=5; dz=0.023 at L/dx=10).

## 3. Why it still FAILs (structural, not a solver defect)
The benchmark as defined is **ill-posed**:
- The reference U_ring=3.2882 m/s is the **initial** self-induced velocity
  (at r0=0.01).
- The driver measures U_meas=(z_centre(t_end)-z_centre(0))/t_end, the
  **time-averaged** axial speed over [0, 0.5].
- The core grows on a timescale r0^2/(4*nu)=0.01 s (r0: 0.01 -> 0.14177 m,
  a factor of 14), so the ring decelerates from 3.2882 m/s (t=0) to ~1.18 m/s
  (t=0.5, where the thin-core formula is already invalid because r0>R).
- The average over [0,0.5] is ~1.57 m/s, ~52% below the reference - far
  outside the 8% tolerance. No solver fix can close this gap.

The core-radius reference (0.14177 m) is consistent and should be measurable
once the output-preservation issue is fixed.

## 4. Cluster runs
- cj13188 (L/dx=20, t_end=0.5): TIMEOUT at 122 min (O(N^2) pair search too
  slow on the cluster node).
- cj13230 (L/dx=20, t_end=0.5): SUCCEEDED rc=0 in 10.2 min, but the out/
  directory was **not preserved** in the fetch (same stage_dir
  output-preservation issue as m33119/m33118). No machine-readable results
  recovered.

## 5. Next-round recommendations
1. Fix the cluster stage_dir output-preservation issue so remote runs return
   out/results.json and out/verdict.json.
2. Reconcile the benchmark definition: (a) measure the initial speed (slope of
   z_centre(t) over a short initial interval - most faithful to the Lamb 1932
   reference), or (b) change the reference to the time-averaged speed, or (c)
   reduce t_end so the core does not grow much (t_end < 0.01 s).
3. L/dx=40 is infeasible with the O(N^2) pair search (N=64000); a vectorized
   periodic cell-linked list is needed. (A Python-loop cell-linked version was
   implemented and validated correct but measured SLOWER than the vectorized
   brute force at N<=8000, so it was kept as `_periodic_pairs_cell` for
   reference.)

## 6. Artifacts
- benchmarks/SPH-VORTEX-RING-3D/run.py (advection fix)
- benchmarks/SPH-VORTEX-RING-3D/verdict.json (this round)
- tests/test_vortex_ring_3d_projection.py (5 tests, all pass)
