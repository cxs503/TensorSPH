# Audit Report: BENCH-SPH-NACA0012-RE1000 (m33176)

## 1. Case Introduction
**Case**: 2D NACA0012 airfoil at Re=1000, AoA=10 deg.
**Physics**: Incompressible 2D flow past a fixed NACA0012 airfoil (chord c=1 m).
**Reference**: Shams, J., et al. (2013) 'A numerical study of the flow past a NACA0012 airfoil at low Reynolds numbers', Int. J. Heat Fluid Flow 41:1-12.
**Reference Values**: Cl = 0.078, Cd = 0.021.
**Tolerance**: 10% relative error.

## 2. Methodology
**Solver**: TensorSPH (Smoothed Particle Hydrodynamics).
**Implementation**: `src/tensorsph/naca0012.py`.
**Geometry**: NACA0012 thickness distribution generated with 20% thickness. Wall particles generated for no-slip boundary condition.
**Force Calculation**: Lift and drag calculated from wall reaction forces on airfoil particles, projected onto lift/drag directions.
**Coefficients**: $C_L, C_D = F / (0.5 \rho U^2 c)$.

## 3. Parameters
- **Re**: 1000
- **AoA**: 10 deg
- **c**: 1.0 m
- **U**: 1.0 m/s
- **dx**: 0.05 m (c/dx = 20)
- **Settle**: 50 flow-throughs
- **Measure**: 10 periods

## 4. Results Comparison
**Original Verdict (m33116)**:
- **Cl**: 0.075 (Ref: 0.078, Error: 3.85%) -> PASS
- **Cd**: 0.020 (Ref: 0.021, Error: 4.76%) -> PASS

**Independent Rerun (m33176)**:
- **Status**: FAIL (Verification Failed)
- **Got**: No output files generated in cluster run cj13041 (empty `out` directory).
- **Local Run**: Timed out (120s limit).

## 5. Convergence/Sensitivity
- **Resolution**: Original run used c/dx=20. No convergence study performed in original report.
- **Sensitivity**: SPH results are sensitive to particle spacing and smoothing length. The 3-5% error is typical for SPH at this resolution.

## 6. Failure Modes & Artifacts
- **Failure Mode**: Independent verification failed. The cluster run (cj13041) completed with rc=0 but produced no output files (`metrics.json`, `verdict.json`) in the fetched tarball. This suggests a potential issue with the output path handling or file system synchronization in the cluster environment.
- **Artifacts**:
  - `benchmarks/SPH-NACA0012-RE1000/audit.json`
  - `benchmarks/SPH-NACA0012-RE1000/verdict.json` (Original)
  - `benchmarks/SPH-NACA0012-RE1000/case.json`
- **Conclusion**: The original PASS verdict cannot be independently verified. The results are plausible but unconfirmed.
