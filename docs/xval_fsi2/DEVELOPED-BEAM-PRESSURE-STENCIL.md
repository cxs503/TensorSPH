# Extrapolation of pressure from fluid neighbours onto the developed beam

Restart the 10 mm FSI2 half-clamp state at 25.00004 s and inspect the first traction evaluation of its first strong-coupling iteration. Freeze the fluid positions and pressures supplied by the solver. Enumerate all fluid points independently of its neighbour list. Keep fluid-side points within two smoothing lengths and reconstruct the two-dimensional cubic spline weights. For each station compute the affine intercept using the singular value decomposition of the weighted design [1, Δx/h, Δy/h]. The production solver uses centred two-by-two covariance equations. The two intercepts agree to 7.82e-11 Pa across all 70 wall stations. This comparison tests the operator on the same input pressures; it does not supply an experimental wall-pressure trace.

An affine intercept is a weighted sum of the neighbour pressures. The coefficients sum to one and may have both signs. Their one-norm bounds the change in the intercept if each sampled pressure changes by at most 1 Pa. 29 stations give an intercept outside the neighbour interval by more than 1e-8 Pa. At station 64 the sample range is [0.000, 3344.065] Pa; the fitted intercept is 13274.105 Pa. Station 10 has the highest amplification, 93.914, and its actual extrapolation outside the sample range is 0.0000 Pa. Station indices start at zero. The upper beam face precedes the lower face in the solver ordering.

[Per-station pressure bounds, amplification and independent fit](assets/beam-pressure-25s-stencil.json) · [Moving-beam trajectories](DEVELOPED-BEAM-AFFINE-TRACTION.md) · [Analytic strip](AFFINE-BEAM-PRESSURE.md)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_developed_pressure_stencil.py docs/xval_fsi2/assets/beam-pressure-25s-state.npz --check-against docs/xval_fsi2/assets/beam-pressure-25s-stencil.json
```
