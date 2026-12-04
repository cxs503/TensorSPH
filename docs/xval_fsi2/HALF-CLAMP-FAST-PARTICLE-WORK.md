# Pressure and viscous work during the FSI2 speed excursion

Use the [archived 10 mm half-cell clamp case](HALF-CLAMP-FAST-PARTICLES.md). On each of 20 accepted steps select the particle with the greatest final speed. After the interface solve, re-evaluate the final fluid acceleration at exactly the same pre-update coordinates, velocities, masses and moving boundaries, setting kinematic viscosity to zero. Verify identical pressure and density fields. With gravity and surface tension zero, this yields the pressure acceleration. Its difference from the full acceleration gives the viscous contribution. For each contribution dot the velocity increment with the average of that particle’s pre- and post-update velocities. Compare their sum with the independently measured kinetic energy difference per unit mass. The fastest particle is selected anew on every step, so changes across rows may represent different particles. Two replays reproduce every reported value.

| Accepted time (s) | Speed (m/s) | Pressure work (J/kg) | Viscous work (J/kg) | Kinetic energy change (J/kg) |
|---:|---:|---:|---:|---:|
| 28.31400 | 4.965037 | +0.672293 | -0.012938 | +0.659355 |
| 28.31452 | 5.065549 | +0.520086 | -0.015987 | +0.504099 |
| 28.31816 | 5.232493 | +0.046493 | -0.043151 | +0.003342 |
| 28.32336 | 5.011360 | -0.071722 | -0.068613 | -0.140335 |
| 28.32388 | 4.985844 | -0.057713 | -0.069834 | -0.127547 |

Maximum absolute closure residual over the 20 samples is 2.526e-15 J/kg. The work budget measures the discrete force contributions during these updates. It does not supply an independent experimental particle trajectory.

[Per-step results](assets/reflected-half-clamp-fast-particle-work.json)

```sh
export PYTHONPATH=src:benchmarks/xval_fsi2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .01 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --ckpt /tmp/fsi2-speed-25.pt --ckpt-every 200 --tag fast-replay --out-dir /tmp/fsi2-speed
python benchmarks/xval_fsi2/replay_speed_work.py /tmp/fsi2-speed-25.pt docs/xval_fsi2/assets --check-against docs/xval_fsi2/assets/reflected-half-clamp-fast-particle-work.json
```
