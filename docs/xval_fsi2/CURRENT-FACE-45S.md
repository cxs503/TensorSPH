# 从静止起步，变形梁面压力积分对 FSI2 长时升力和位移有何影响？

在 20 mm 间距的 FSI2 流固耦合算例中，两组均从静止起步，指定 Re=100、Ae=1400、固液密度比 10，采用 10 s 入口渐增、半网格夹持和 Aitken 迭代。保持压力插值与其余积分设置相同，只改变上下梁面的压力积分。对照组按参考梁长取梯形权重，实验组按变形后的各面线段积分。

目标窗口为 35–45 s。先检查实际推进时间、终止状态、最小净距、未收敛样本及周期性判据，再解释升力系数半幅和梁尖横向振幅。整段未完成时保留终止状态并暂缓评分。独立文献给出整体升力系数半幅 4.684，梁尖横向振幅参考值见同一记录的 tip_reference_mm。

该参考的梁尖横向半幅为 80.60 mm。练习：用各行的周期除入实际窗口时长，检查是否有三个完整周期，再对照前后半段振幅比。周期性判据暂缓时，表中振幅只描述这个观测窗口。

用总升力达到峰和谷的同一对时刻，分别求梁面压力、圆柱压力与黏性载荷的半差，并除以同一动压与直径的乘积。把表中三项相加，检查是否恢复第一表的整体升力系数半幅。

| 面积分 | 实际末时 (s) | 升力系数半幅 | 梁尖半幅 (mm) | 尖端判据 |
|---|---:|---:|---:|---|
| 参考梁长 | 44.99976 | 160.75887747972484 | 46.110429235628274 | withheld |
| 当前线段 | 44.99976 | 128.16229846635065 | 49.227505451905266 | withheld |

| 面积分 | 窗口周期数 | 后半 / 前半振幅 | 周期 (s) | 未收敛样本 |
|---|---:|---:|---:|---:|
| 参考梁长 | 4.888 | 0.644 | 2.0457 | 0 |
| 当前线段 | 1.658 | 0.559 | 6.0310 | 0 |

| 面积分 | 升力谷 / 峰时刻 (s) | 梁面压力贡献 | 圆柱压力贡献 | 黏性力贡献 |
|---|---:|---:|---:|---:|
| 参考梁长 | 35.5784 / 43.2047 | 132.09329 | 28.68636 | -0.02077 |
| 当前线段 | 43.9213 / 43.5978 | 112.98466 | 15.13241 | 0.04524 |

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p /tmp/fsi2-face-45
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --fluid-side-beam-pressure --trapezoidal-beam-traction --tag fluid-side-mean-trapezoid-dx002 --out-dir /tmp/fsi2-face-45
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 45 --t-measure-start 35 --solver aitken --max-iter 6 --beam-modes --reflected-outlet --half-cell-clamp --fluid-side-beam-pressure --trapezoidal-beam-traction --deformed-face-pressure --tag deformed-face-dx002 --out-dir /tmp/fsi2-face-45
python benchmarks/xval_fsi2/verify_pressure_window.py /tmp/fsi2-face-45 --compare-deformed-faces --window 35 45 --verify-startup --check-against docs/xval_fsi2/assets/fluid-side-quadrature-45s/current-face-45s.json
```

[完整评分](assets/fluid-side-quadrature-45s/current-face-45s.json) · [制造压力场核验](DEFORMED-FACE-PRESSURE.md)
