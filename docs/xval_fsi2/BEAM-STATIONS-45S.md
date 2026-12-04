# Which parts of the beam contribute to lift over the 35–45 s FSI2 window?

Replay the [20 mm FSI2 case](FLUID-SIDE-QUADRATURE-45S.md) with fluid-side mean pressure under the two endpoint quadratures. Take the whole-body lift maximum and minimum from the complete archived window. Restore each 35 s numerical state and independently integrate to the later of its two extrema. Check every archived history channel at every step along the replay. On both extrema collect the last Aitken iterate’s upper and lower beam pressure forces and verify their sum against the archived beam lift. Divide each station’s signed half-difference by 2 N/m. Partitions use normalized reference station positions in [0,1/3), [1/3,2/3) and [2/3,1]. Their sum recovers the [previously verified beam contribution](QUADRATURE-LIFT-PARTITION.md); cylinder pressure and viscosity complete the total. The published periodic whole-body reference half-range is 4.684.

| Quadrature | Minimum time (s) | Maximum time (s) | Total half-range | Root third | Middle third | Tip third |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 36.30640 | 43.91712 | 197.65941 | 72.53304 | 37.05577 | 44.05912 |
| Trapezoidal | 35.57840 | 43.20472 | 160.75888 | 57.18094 | 48.06197 | 26.85038 |

[Station arrays](assets/fluid-side-quadrature-45s/beam-stations-45s.json) · [Independent short-window 10 mm control](DEVELOPED-SPANWISE-LIFT.md)

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/replay_lift_stations_45s.py docs/xval_fsi2/assets/fluid-side-quadrature-45s/fluid-side-mean-dx002-35s-state.npz docs/xval_fsi2/assets/fluid-side-quadrature-45s/similarity_corrected_fluid-side-mean-dx002.npz > /tmp/stations-0.json
python benchmarks/xval_fsi2/replay_lift_stations_45s.py docs/xval_fsi2/assets/fluid-side-quadrature-45s/fluid-side-mean-trapezoid-dx002-35s-state.npz docs/xval_fsi2/assets/fluid-side-quadrature-45s/similarity_corrected_fluid-side-mean-trapezoid-dx002.npz > /tmp/stations-1.json
python -c "import json; assert [json.load(open('/tmp/stations-%d.json'%i)) for i in range(2)]==json.load(open('docs/xval_fsi2/assets/fluid-side-quadrature-45s/beam-stations-45s.json'))"
```
