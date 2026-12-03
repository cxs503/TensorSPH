# FSI2 rod time-step selection

The 0.35 m by 0.02 m cantilever uses unit out-of-plane width, Young's modulus 56 kPa and a half-mass tip. The fluid mean inlet velocity is 0.2 m/s. For a fluid step Δt, select the smallest integer count s ≥ 1 satisfying Δt ωmax / s ≤ 0.2. This case verifies the structural time integrator and its automatic step selection.

## Independent reference

For N free nodes and spacing h = L/N, form a backward difference matrix D with a unit diagonal and −1 on the first subdiagonal. The axial stiffness is EA DᵀD/h. With B = D² the bending stiffness is EI BᵀB/h³. The diagonal masses are ρAh with ρAh/2 at the free tip. Solve each generalized symmetric eigenproblem Kq = ω²Mq and take the higher of the two maximum frequencies. The lowest axial frequency also has a closed form, 2√(E/ρ) sin(π/(4N))/h.

| Fluid spacing (m) | Solid density (kg/m³) | Sound speed (m/s) | Highest mode | ωmax (rad/s) | Prior → corrected count | Δt ωmax / s |
|---:|---:|---:|---|---:|---:|---:|
| 0.020 | 1000 | 5.000 | axial | 726.17490 | 4 → 4 | 0.188805 → 0.188805 |
| 0.020 | 10000 | 5.000 | axial | 229.63667 | 2 → 2 | 0.119411 → 0.119411 |
| 0.010 | 1000 | 5.000 | bending | 1627.47571 | 5 → 5 | 0.169257 → 0.169257 |
| 0.010 | 10000 | 5.000 | bending | 514.65301 | 2 → 2 | 0.133810 → 0.133810 |
| 0.005 | 1000 | 5.000 | bending | 6713.26211 | 9 → 9 | 0.193939 → 0.193939 |
| 0.005 | 10000 | 5.000 | bending | 2122.91988 | 3 → 3 | 0.183986 → 0.183986 |
| 0.020 | 1000 | 4.715 | axial | 726.17490 | 4 → 5 | 0.200218 → 0.160174 |

The acoustic speed 4.715 m/s is a deliberately selected decision-boundary test. For the six baseline cases the corrected estimate retains the existing step counts. With a 10 nm displacement in the highest axial or bending mode, 400 unloaded production substeps span 11 complete measured cycles in each trial. The measured angular frequencies agree with the symplectic Euler phase reference 2 asin(ωΔt_sub/2)/Δt_sub to relative errors +1.42×10⁻⁶ and −1.02×10⁻⁶. Coupled fluid loading and long-time tip amplitude require separate benchmarks.

## Reproduce

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_rod_substeps.py
python -m pytest -q tests/test_fsi2_strong_coupling.py
```

[Seven cases and both frequency measurements](assets/rod_substep_spectrum.json)
