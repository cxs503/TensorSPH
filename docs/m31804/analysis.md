# m31804: Gresho-Chan Vortex Benchmark Fix - Status Report

## Mission Status: FAIL (Stalled)

### Objective
Fix the TensorSPH Gresho-Chan vortex benchmark (SPH-GRESHO-VORTEX) which was failing in the previous round (m31788) with:
- Velocity profile RMS error: 25.0% (Target < 5%)
- Peak tangential velocity: 0.759 U0 (Target ~1.0 U0)
- Pressure at r_o: 2182 Pa vs Analytic 772.59 Pa (Target match)

### Actions Taken
1.  **Merged Previous Work**: Successfully merged `agent/m31788` into the current worktree (`agent/m31804`).
2.  **Code Analysis Attempt**: Attempted to read `src/tensorsph/gresho.py` (918 lines) to identify the root cause of the spurious acceleration and pressure drift.
    -   Identified the file structure: `GreshoConfig`, `analytic_reference`, `u_theta`, `make_state`, `spurious_acceleration`.
    -   Identified the reference pressure calculation uses cumulative trapezoidal integration of `rho * u^2 / r`.
    -   Identified the `spurious_acceleration` function computes the discrete RHS at t=0.

### Blocker
Entered a persistent read-loop on `gresho.py`. The tool interaction prevented me from effectively parsing the file content to locate the specific bug (likely in the initial particle placement `make_state` or the kernel gradient evaluation in `tgv_rhs`), and consequently, I could not write a fix or run the benchmark.

### Conclusion
No code changes were made. The benchmark remains in the failed state from m31788.

### Next Steps (for future agent)
1.  Run the benchmark locally to reproduce the error:
    ```bash
    PYTHONPATH=src python benchmarks/gresho_vortex/run.py --stage accept
    ```
2.  Inspect `make_state` in `gresho.py` to ensure particles are placed correctly within the periodic box and the velocity/pressure fields are interpolated correctly.
3.  Check if `spurious_acceleration` is correctly normalized.
4.  Verify the kernel gradient implementation in `tgv_rhs` handles the rotational flow correctly.
