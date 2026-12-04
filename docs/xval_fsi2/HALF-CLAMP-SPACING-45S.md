# FSI2 resolution and clamp effects on the same 35–45 s window

Start each run from rest at Re = 100, Ae = 1400, solid/fluid density ratio 10, fluid velocity scale 0.2 m/s and inlet ramp time 10 s. Use the reflected outlet and up to six Aitken iterations. Compare full-cell and half-cell structural clamps separately at particle spacings 20 and 10 mm. Halving spacing also halves the fluid step and changes structural spacing. The nominal physical window is 35–45 s; the record preserves actual first and last accepted sample times. No interpolation enters extrema or the work sum. The fine half-clamp trajectory matches the final integration checkpoint on all archived channels and an independent 240-step startup replay on time, tip displacement and beam-face clearances.

Compute half-amplitude from half the observed range. Compare tip motion to the independent 80.60 mm periodic transverse half-amplitude only when the periodicity and wall checks allow scoring. A measured crossing frequency can be reported even when the physical gate withholds a periodic comparison. Drag and lift use the complete pressure and viscous load on cylinder and beam. The work column subtracts signed wall traction work from face virtual work over complete steps. The first wall exit is measured from startup, including times preceding the scoring window.

| Clamp | dx (mm) | Samples | Tip half-amplitude (mm) | Tip frequency (Hz) | Mean Cd | Half-range Cl | Work difference (J/m) | First wall exit (s) | Tip gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| full | 20 | 9616 | 60.3293 | 0.448933 | 3.86103 | 126.924 | 2.39439 | — | scored |
| full | 10 | 19231 | 206.642 | 0.911493 | 0.50813 | 323.452 | 4.00234 | 11.207 | withheld |
| half | 20 | 9616 | 64.2359 | 0.473366 | 4.37959 | 137.751 | 2.18613 | — | scored |
| half | 10 | 19231 | 202.267 | 1.0647 | 0.930765 | 359.632 | 7.3519 | 36.8758 | withheld |

[Window metrics](assets/reflected-half-clamp-spacing-45s.json) · [Complete fine trajectory](assets/reflected-half-clamp-dx001-45s.npz) · [Fine controls](assets/reflected-half-clamp-dx001-controls.json) · [Full-clamp comparison](assets/reflected-spacing-45s.json) · [Independent FSI2 source](https://doi.org/10.1007/3-540-34596-5_15)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/xval_fsi2/assets
python -m pytest -q tests/test_fsi2_spacing_clamp_controls.py tests/test_fsi2_reference.py tests/test_fsi2_fine_clamp_clearance.py
python benchmarks/xval_fsi2/compare_reflected_spacing.py "$d" --end 45 --half-cell-clamp --check-against "$d/reflected-half-clamp-spacing-45s.json"
python benchmarks/xval_fsi2/compare_reflected_spacing.py "$d" --end 45 --check-against "$d/reflected-spacing-45s.json"
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .01 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --tag fine-half --out-dir /tmp/fsi2-half-clamp
```
