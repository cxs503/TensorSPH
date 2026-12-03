# FSI2 beam-face clearance with two root discretizations through 25.00004 s

Start from rest with the same 10 mm particle spacing, reflected outlet, 10 s inlet ramp, equal pressure weights and Aitken coupling. Re = 100, density ratio = 10, Ae = 1400 and Poisson ratio = 0.4. Change only the root clamp from a full cell to a half cell. Compare the first 48077 accepted samples of both runs, dt = 0.00052 s. Use the first strictly negative signed distance of the two-sided beam boundary from the physical walls of the 0.41 m channel. Check the tip centreline separately. Three straight-beam tests compare actual face clearance with the analytic normal offset (half thickness times the cosine of the beam inclination).

| Clamp | Minimum bottom clearance (mm) | Minimum top clearance (mm) | Outside samples, bottom / top | First bracket (s) |
|---|---:|---:|---:|---|
| full | -6.0681 | -4.5430 | 124 / 88 | 11.20652–11.20704 |
| half | 3.0114 | 15.1331 | 0 / 0 | — |

The bracket is the last accepted inside position and the next accepted outside one. Negative clearance is a violation of wall exclusion. The number of outside samples measures persistence on this fixed timestep. It does not count individual impacts. The finite startup interval is scored for geometry only. The nonlinear runs have an independent 240-step half-clamp prefix replay and a 48077-step comparison of their archived clearance histories. To replay all 48077 half-clamp samples, change the reproduction end time from 0.1248 to 25.00004 s.

[Quantitative results](assets/fine-clamp-clearance-48077.json) · [Half-clamp sampled fields](assets/reflected-half-clamp-dx001-48077.npz) · [Half-clamp controls](assets/reflected-half-clamp-dx001-controls.json) · [Full-clamp trajectory](assets/reflected-outlet-dx001-25s.npz) · [Turek–Hron benchmark](https://doi.org/10.1007/3-540-34596-5_15)

```bash
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/xval_fsi2/assets
python benchmarks/xval_fsi2/compare_fine_clamp_clearance.py "$d" --samples 48077 --check-against "$d/fine-clamp-clearance-48077.json"
python -m pytest -q tests/test_fsi2_fine_clamp_clearance.py
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .01 --t-end .1248 --t-measure-start 0 --solver aitken --max-iter 6 --reflected-outlet --beam-modes --half-cell-clamp --tag half-prefix --out-dir /tmp/fsi2-clamp-replay
python benchmarks/xval_fsi2/compare_fine_clamp_clearance.py "$d" --samples 48077 --half-replay /tmp/fsi2-clamp-replay/similarity_corrected_half-prefix.npz
```
