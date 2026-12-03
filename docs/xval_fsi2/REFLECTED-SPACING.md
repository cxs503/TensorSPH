# FSI2 reflected-outlet spacing comparison

Use reflected outlet velocities and the original full-cell clamp. The two runs have Re = 100, Ae = 1400, solid/fluid density ratio 10, a 10 s inlet ramp and at most six Aitken iterations. Halving particle spacing also refines the beam stations and halves the fluid step. Compare the complete 15–25 s window at both resolutions, with the velocity scale 0.2 m/s. The independent periodic reference transverse tip half-amplitude is 80.60 mm.

| Spacing (mm) | Accepted steps from rest | Window tip half-amplitude (mm) | Window particle counts, first → last | Unconverged accepted steps in window | Periodic gate |
|---:|---:|---:|---|---:|---|
| 20 | 24,038 | 78.196 | 2653 → 2647 | 0 | Withheld, nonstationary oscillation |
| 10 | 48,077 | 186.031 | 10575 → 10553 | 0 | Withheld, nonstationary oscillation and wall exit |

With 10 mm spacing the first observed negative beam-surface clearance occurs at 11.20704 s at the top wall (−0.33068 mm). The beam-tip centreline first exits at 15.22144 s at the bottom. Particle injection and removal account for every step's count change at both spacings. A converged interface iteration and conserved particle ledger can therefore coexist with an inadmissible physical response. The two half-amplitudes describe transient motion. The archive includes force coefficients and interface work measured on the same windows.

The [fine history](assets/reflected-outlet-dx001-25s.npz) is the complete 25 s prefix of the ongoing integration with [these driver controls](assets/reflected-outlet-dx001-25s-controls.json). The rounded fine-grid end is 25.00004 s; the coarse-grid end is 24.99952 s. The fine prefix was checked field by field against the saved integration checkpoint. The [coarse history](assets/reflected-outlet-dx002-25s.npz) and [matched-window report](assets/reflected-spacing-25s.json) permit independent postprocessing.

```bash
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets
python benchmarks/xval_fsi2/compare_reflected_spacing.py "$d" --end 25 --check-against "$d/reflected-spacing-25s.json"
```

To integrate the fine physical history from rest with the original driver, use a checkout at commit `5f80738e13838f1b83529f0f9da01b9036032345`. The following run ends at the same accepted step as the extracted prefix.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .01 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --tag fine --out-dir /tmp/fsi2-reflected
```

[Independent reference sources and dimensional values](../../benchmarks/xval_fsi2/reference/canonical/sources.json)

## 25–35 s window

The fine history reproduces every archived channel of the preceding prefix. Use the same full-cell clamp and reflected outlet, retaining the complete startup history for physical admissibility.

| Spacing (mm) | Window tip half-amplitude (mm) | Mean drag coefficient | Window particle counts, first → last | Periodicity status |
|---:|---:|---:|---|---|
| 20 | 59.1543 | 3.76800 | 2646 → 2636 | withheld |
| 10 | 190.6193 | -1.31926 | 10553 → 10572 | withheld |

[Matched observations and gate reasons](assets/reflected-spacing-35s.json) · [Fine trajectory](assets/reflected-outlet-dx001-35s.npz)

```bash
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets
python benchmarks/xval_fsi2/compare_reflected_spacing.py "$d" --end 35 --check-against "$d/reflected-spacing-35s.json"
```

## 35–45 s window

The fine history reproduces every archived channel of the preceding prefix. Use the same full-cell clamp and reflected outlet, retaining the complete startup history for physical admissibility.

| Spacing (mm) | Window tip half-amplitude (mm) | Mean drag coefficient | Window particle counts, first → last | Periodicity status |
|---:|---:|---:|---|---|
| 20 | 60.3293 | 3.86103 | 2636 → 2666 | scored |
| 10 | 206.6417 | 0.50813 | 10572 → 10527 | withheld |

[Matched observations and gate reasons](assets/reflected-spacing-45s.json) · [Fine trajectory](assets/reflected-outlet-dx001-45s.npz)

```bash
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets
python benchmarks/xval_fsi2/compare_reflected_spacing.py "$d" --end 45 --check-against "$d/reflected-spacing-45s.json"
```
