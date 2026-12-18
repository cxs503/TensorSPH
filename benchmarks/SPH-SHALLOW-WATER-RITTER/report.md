# SPH-SHALLOW-WATER-RITTER Benchmark Verification Report

## 1. Case Introduction
**Ritter (1892) Shallow-Water Dam-Break**
A semi-infinite reservoir of still water (depth $h_0 = 1.0$ m) is released onto a dry, frictionless bed at $t=0$. The exact Ritter solution for the front position is $x_f(t) = x_{dam} + 2\sqrt{gh_0}t$. At $t=1.0$ s, the front should be at $x_f = 6.264$ m (relative to the dam). The depth at the dam section is $h = 4/9 h_0 = 0.444$ m.

## 2. Method
The benchmark is implemented using the **WCSPH** (Weakly Compressible Smoothed Particle Hydrodynamics) solver in TensorSPH.
- **Solver**: `tensorsph.dam_break.run_case`
- **Initialization**: `hydrostatic_init=False` (uniform mass for particle depth validity)
- **Sound Speed**: $c_s = 10 c_0$ (where $c_0 = \sqrt{gh_0}$)
- **Boundary**: Free-slip walls (`wall_friction=0.0`)
- **Time Step**: CFL condition with `max_courant=0.3`

## 3. Parameters
- **Gravity**: $g = 9.81$ m/s²
- **Reservoir Width**: $L = 10.0$ m
- **End Time**: $t_{end} = 1.5$ s
- **Resolutions**: $h/dx = 10, 16, 24$

## 4. Results
The front position at $t=1.0$ s and depth at the dam are compared against the Ritter solution.

| Resolution ($h/dx$) | Front at $t=1.0$ (m) | Ritter Ref (m) | Rel Error (%) | Depth at Dam (m) | Ritter Ref (m) | Rel Error (%) |
|---------------------|----------------------|----------------|---------------|------------------|----------------|---------------|
| 10                  | 4.19                 | 6.26           | 33.1          | 0.40             | 0.44           | 10.0          |
| 16                  | 4.49                 | 6.26           | 28.3          | 0.45             | 0.44           | 1.3           |
| 24                  | 4.61                 | 6.26           | 26.5          | 0.50             | 0.44           | 12.5          |

**Verdict**: **FAIL** (Front error 26.5-33.1% > 5% tolerance)

## 5. Convergence & Sensitivity
- The front error decreases slightly with refinement (33.1% -> 26.5%), indicating some convergence.
- However, the error remains well above the 5% tolerance even at the finest resolution ($h/dx=24$).
- The depth error is inconsistent (10% -> 1.3% -> 12.5%), likely due to the discrete nature of particle counting near the dam.

## 6. Failure Mode & Analysis
The primary failure mode is the **WCSPH "dry-front" lag**.
- In standard WCSPH, particles at the free surface have truncated kernel support (no neighbors on the dry side).
- This leads to a vanishing pressure term for these particles, so they are not pushed forward as effectively as in the inviscid Ritter solution.
- This is a fundamental limitation of the WCSPH formulation for dam-break problems on dry beds.
- The error is consistent with previous benchmarks (`ritter_limit`) which reported errors of 6-20% for similar aspect ratios.
- **Recommendation**: A shallow-water (depth-averaged) SPH formulation with a well-balanced pressure gradient is required to accurately capture the Ritter rarefaction fan. Alternatively, a much finer resolution ($H/dx \ge 40$) with a higher sound-speed ratio might reduce the error, but at significant computational cost.

## 7. Artifacts
- `benchmarks/SPH-SHALLOW-WATER-RITTER/run.py`: Benchmark runner
- `benchmarks/SPH-SHALLOW-WATER-RITTER/case.json`: Case specification
- `benchmarks/SPH-SHALLOW-WATER-RITTER/results.json`: Simulation results
- `benchmarks/SPH-SHALLOW-WATER-RITTER/verdict.json`: Verification verdict
