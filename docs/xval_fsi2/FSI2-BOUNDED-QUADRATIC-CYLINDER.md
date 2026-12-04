# 限制壁面压力放大倍数，会如何改变圆柱阻力？

取 FSI2 检查点约 35 s 时的流体粒子与圆柱几何，粒距 20 mm，周向有 16 个测点。假设每个粒子的压力扰动都在 ±1 Pa 以内，要求控制所有测点的最大扰动，同时观察外推偏差与整物体阻力的变化。

```text
粒子压力 → 二次拟合或低阶回退 → 每个测点的截距权重
                                     ↓ 超过指定放大倍数时向核平均靠拢
                          壁面压力 → 沿圆周积分压力合力
```

设截距的权重向量为 w，G=Σ|wᵢ|；非负的核平均权重之和为 1。给定上限 L≥1，若 G>L，用系数 (L−1)/(G−1) 保留高阶重构与核平均的差，其余部分取核平均。三角不等式给出混合权重的绝对值和不超过 L。系数仅依赖几何与上限，因此此处的压力响应是线性的。参考实现对带权设计矩阵做奇异值分解，并输入能达到各方向最坏载荷的压力扰动。另用解析压力 p=2+3x−y+x²+2xy−3y² Pa 测量截距偏差，x 和 y 为以圆心为原点、以半径归一化的坐标。

| 上限 L | 最大站点增益 | 最坏水平力差 (N/m) | 最坏竖直力差 (N/m) | 解析压力最大误差 (Pa) |
|---:|---:|---:|---:|---:|
| 1 | 1.000000 | 0.190837 | 0.191232 | 1.49077 |
| 2 | 1.981958 | 0.286659 | 0.301228 | 1.15796 |
| 4 | 3.800127 | 0.405840 | 0.393945 | 0.671404 |
| 8 | 7.408584 | 0.548202 | 0.444397 | 3.37508e-14 |

从同一检查点运行 240 步，其他 31 个轨迹通道与独立归档逐样本一致。在此短窗，默认一次拟合、未限制二次拟合、上限 2 的二次拟合，其阻力系数半幅分别为 42.140、82.841、62.044。这一观测衡量短窗载荷对压力重构的敏感性。物理阻力的精度仍需充分发展后的时间窗与独立参考验证。

## 复算

```bash
export PYTHONPATH=.:src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets/fluid-side-quadrature-45s
for cap in 1 2 4 8; do python benchmarks/xval_fsi2/verify_cylinder_pressure_sensitivity.py "$d" --amplification-limit "$cap" > "/tmp/frozen-$cap.json"; done
python benchmarks/xval_fsi2/verify_developed_quadratic_cylinder.py "$d" --amplification-limit 2 >/tmp/developed.json
python -m pytest -q tests/test_quadratic_pressure_gain_limit.py
```

归档 JSON 的 frozen 数组依次对应四份冻结结果，dynamic 对应 240 步复算。两次运行的每份输出均逐字节一致。生产算例入口接受 `--cylinder-load-arm quadratic_affine --cylinder-pressure-amplification-limit 2`。恢复检查点时核对上限，默认仍为一次拟合。

[完整载荷界、压力误差与动态对照](assets/fluid-side-quadrature-45s/bounded-quadratic-cylinder.json) · [未限制的独立 SVD 对照](FSI2-CYLINDER-PRESSURE-SENSITIVITY.md)
