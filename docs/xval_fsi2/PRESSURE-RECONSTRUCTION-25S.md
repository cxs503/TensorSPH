# Pressure reconstruction over the 15–25 s FSI2 window

From rest use the 20 mm reflected-outlet, half-cell-clamp case with Re = 100, Ae = 1400, material density ratio 10 and a 10 s inlet ramp. Use Aitken coupling with at most six iterations. Integrate three models independently. The fresh all-neighbour control uses a kernel mean; the second uses only those on the fluid side; the third also fits an affine pressure with a geometry-based amplification limit of two. Full time histories use the same fluid step. The published tip transverse half-range is 80.60 mm and lift-coefficient half-range 4.684. Force coefficients use the total pressure and viscous loads on the cylinder and beam.

Each displayed amplitude uses half the range across every sample of a complete 15–25 s window. The minimum beam clearance covers the entire integration; the unconverged count covers the measurement window. Tip errors are scored only if the physical wall and periodicity gates admit the run. An aborted trajectory retains its actual endpoint. Numerical histories match the final checkpoints and an independent 120-step restart from zero on six channels.

| Pressure | End time (s) | Tip y half-range (mm) | Lift half-range | Mean drag coefficient | Minimum wall clearance (mm) | Unconverged samples | Tip gate |
|---|---:|---:|---:|---:|---:|---:|---|
| All-neighbour mean | 24.99952 | 71.8332 | 121.8137 | 3.5904 | 124.0631 | 0 | withheld |
| Fluid-side mean | 24.99952 | 48.2825 | 149.9612 | 2.9909 | 133.5554 | 1 | scored |
| Fluid-side affine with limit 2 | 24.99952 | 103.1779 | 297.4888 | 4.7021 | 87.3955 | 2 | withheld |

[Full scores, unrounded errors and plot samples](assets/pressure-reconstruction-25s.json) · [Published benchmark](https://doi.org/10.1007/3-540-34596-5_15) · [Local extrapolation control](DEVELOPED-BEAM-PRESSURE-AMPLIFICATION.md)

[similarity_corrected_fluid-side-all-dx002](assets/similarity_corrected_fluid-side-all-dx002.npz) · [similarity_corrected_fluid-side-mean-dx002](assets/similarity_corrected_fluid-side-mean-dx002.npz) · [similarity_corrected_fluid-side-limited-dx002](assets/similarity_corrected_fluid-side-limited-dx002.npz)

```bash
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --tag fluid-side-all-dx002 --out-dir /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --fluid-side-beam-pressure --tag fluid-side-mean-dx002 --out-dir /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --fluid-side-beam-pressure --affine-beam-pressure --beam-pressure-amplification-limit 2 --tag fluid-side-limited-dx002 --out-dir /tmp/fsi2-pressure-replay
python benchmarks/xval_fsi2/verify_pressure_window.py /tmp/fsi2-pressure-replay --verify-startup --check-against docs/xval_fsi2/assets/pressure-reconstruction-25s.json
```
