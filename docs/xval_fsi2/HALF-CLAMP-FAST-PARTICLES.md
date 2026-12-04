# Locating the fluid speed excursion in the fine half-cell clamp FSI2 trajectory

Restart the [35 s benchmark](HALF-CLAMP-SPACING-35S.md) from its 25 s checkpoint at 10 mm spacing. Verify all checkpoint history channels against the archived prefix. During replay compare every returned history channel on every accepted step to the original NPZ. Read particle positions and velocities from accepted states during the speed excursion and the immediately preceding and following steps. The time-local maximum can belong to different particles on different steps.

The speed limit is 5.0 m/s. Over 18 accepted samples (28.31452–28.32336 s) the maximum exceeds the limit. At the peak of 5.232493 m/s, t=28.31816 s, the fastest particle is at x=0.313700, y=0.237083 m. Its distance to the nearest beam node is 0.010527 m, its vertical channel-wall clearance is 0.172917 m and its signed distance upstream of the outlet is 2.186300 m. The maximum simultaneous count above the limit is 1. These distances quantify location; identifying the producing force requires additional field data. Two independent replays reproduced the [per-step particle measurements](assets/reflected-half-clamp-fast-particles.json). The 80.60 mm periodic transverse reference remains withheld for this window.

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .01 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --ckpt /tmp/fsi2-speed-25.pt --ckpt-every 200 --tag fast-replay --out-dir /tmp/fsi2-speed
python benchmarks/xval_fsi2/replay_speed_excursion.py /tmp/fsi2-speed-25.pt docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/reflected-half-clamp-fast-particles.json
```
