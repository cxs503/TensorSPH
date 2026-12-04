# 从相同的 35 秒状态切换梁面压力积分，接下来 240 步的升力怎样改变？

恢复 20 mm 粒子间距、梯形梁面积分的 35 s 检查点，保留入口、出口、夹持条件、压力取样和 Aitken 迭代参数。首先复算原方案，并逐步、逐通道核对原始 45 s 存档。然后重新载入同一份粒子、梁和迭代状态，只将梁面压力改为当前面线段上的一致节点载荷。

分别在同一短窗口内记录全体升力和梁面压力升力的半幅，以及末端位移。用峰谷差除以 2 得到半幅，再除以 2 N/m 得到升力系数。不同方案在窗口外的相位与周期需要另行测量。独立周期参考半幅为 4.684，本短窗口仅用于判断改变积分方式后的瞬态响应。

| 积分方案 | 起止时间 (s) | 整体升力系数半幅 | 梁面升力系数半幅 | 末态尖端位移 (m) |
|---|---|---:|---:|---:|
| 参考梁长 | 35.00016–35.24976 | 113.947661 | 108.514020 | 0.001345 |
| 当前面线段 | 35.00016–35.24976 | 122.295017 | 116.669651 | 0.002740 |

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/compare_deformed_face_pressure_window.py docs/xval_fsi2/assets/fluid-side-quadrature-45s > /tmp/deformed-pressure-window.json
cmp /tmp/deformed-pressure-window.json docs/xval_fsi2/assets/fluid-side-quadrature-45s/deformed-face-pressure-window.json
```

[窗口回归结果](assets/fluid-side-quadrature-45s/deformed-face-pressure-window.json) · [35 秒存档的工况来源](FLUID-SIDE-QUADRATURE-45S.md)
