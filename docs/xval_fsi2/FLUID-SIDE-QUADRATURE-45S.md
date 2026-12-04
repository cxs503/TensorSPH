# End station traction quadrature over the 35–45 s FSI2 window

From rest use the 20 mm reflected-outlet, half-cell-clamp case with Re = 100, Ae = 1400, material density ratio 10 and a 10 s inlet ramp. Use Aitken coupling with at most six iterations. Use fluid-side mean pressure for both trajectories. Compare uniform beam station lengths with composite trapezoidal lengths, halving the weights at the two endpoints of each face. Full time histories use the same fluid step. The published tip transverse half-range is 80.60 mm and lift-coefficient half-range 4.684. Force coefficients use the total pressure and viscous loads on the cylinder and beam.

Each displayed amplitude uses half the range across every sample of a complete 35–45 s window. The minimum beam clearance covers the entire integration; the unconverged count covers the measurement window. Tip errors are scored only if the physical wall and periodicity gates admit the run. An aborted trajectory retains its actual endpoint. Numerical histories match the final checkpoints and the full previously archived 35 s prefixes, an independent 120-step continuation from each 35 s checkpoint on every channel, and a 120-step replay from rest on six channels.

| Quadrature | End time (s) | Tip y half-range (mm) | Lift half-range | Mean drag coefficient | Minimum wall clearance (mm) | Unconverged samples | Tip gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Uniform | 44.99976 | 52.3074 | 197.6594 | 3.6516 | 118.8244 | 1 | scored |
| Trapezoidal | 44.99976 | 46.1104 | 160.7589 | 4.0809 | 141.0824 | 0 | withheld |

[Full scores, unrounded errors and plot samples](assets/fluid-side-quadrature-45s/fluid-side-quadrature-45s.json) · [Published benchmark](https://doi.org/10.1007/3-540-34596-5_15) · [Local extrapolation control](DEVELOPED-BEAM-PRESSURE-AMPLIFICATION.md)

[similarity_corrected_fluid-side-mean-dx002](assets/fluid-side-quadrature-45s/similarity_corrected_fluid-side-mean-dx002.npz) · [similarity_corrected_fluid-side-mean-trapezoid-dx002](assets/fluid-side-quadrature-45s/similarity_corrected_fluid-side-mean-trapezoid-dx002.npz)

```bash
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --fluid-side-beam-pressure --tag fluid-side-mean-dx002 --out-dir /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --fluid-side-beam-pressure --trapezoidal-beam-traction --tag fluid-side-mean-trapezoid-dx002 --out-dir /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/verify_pressure_window.py /tmp/fsi2-pressure-replay --compare-fluid-side-quadrature --window 35 45 --verify-startup --check-against docs/xval_fsi2/assets/fluid-side-quadrature-45s/fluid-side-quadrature-45s.json
```
