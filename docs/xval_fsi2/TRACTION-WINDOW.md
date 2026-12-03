# FSI2 beam traction integration at 35–45 s

At 20 mm particle spacing the two runs use reflected outlet velocity, a half-cell beam clamp, six Aitken iterations at most and matching physical similarity groups. The quadrature changes the weights on the first and last stations of each beam face. The uniform control resumes the published 35 s state. The trapezoidal arm runs from rest.

| Quadrature | Tip transverse half-range (mm) | Tip window verdict | Mean drag coefficient | Lift coefficient half-range | Force samples |
|---|---:|---|---:|---:|---:|
| uniform | 64.23589 | scored | 4.38339 | 137.75063 | 9615 |
| trapezoidal | 44.59343 | scored | 3.39513 | 122.35590 | 9615 |

[Original reference](../../benchmarks/xval_fsi2/reference/canonical/sources.json) gives a transverse periodic half-amplitude of 80.60 mm. The [comparison](assets/traction-window-comparison.json) includes the periodicity verdict and reasons, independently converted force coefficients and work. The [paired trajectories and metadata](assets/beam-traction-window) include every accepted step. Body force and work use only newly computed increments after the uniform restart. The window includes one earlier tip sample.

From the repository root, reproduce the observed comparison or run both quadratures from rest (the uniform from-rest run uses the current pressure diagnostic throughout).

```bash
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets
python benchmarks/xval_fsi2/compare_traction_window.py "$d" --check-against "$d/traction-window-comparison.json"
for arm in uniform trapezoidal; do
  args=()
  if [ "$arm" = trapezoidal ]; then args+=(--trapezoidal-beam-traction); fi
  python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --reflected-outlet --beam-modes --half-cell-clamp "${args[@]}" --tag "$arm" --out-dir /tmp/fsi2-traction
done
```
