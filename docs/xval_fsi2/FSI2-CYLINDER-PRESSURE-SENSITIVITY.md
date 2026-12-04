# 1 Pa 的粒子压力扰动能改变多少圆柱载荷？

在 FSI2 的 35 s 检查点冻结流体粒子位置，粒距为 20 mm，固壁上保留 16 个圆柱测点。假设每个流体粒子上的压力变化都介于 −1 与 +1 Pa。求单位展长圆柱在 x 或 y 方向上可能发生的最大压力合力变化。两个方向分别求极值，可对应不同扰动。

```text
流体粒子压力变化 δpⱼ（每个最多 1 Pa）
      ↓ 按各站独立邻域拟合
圆柱测点的压力变化 δpᵢ
      ↓ 沿外法向取负，乘弧长，沿圆周求和
水平阻力变化 δFₓ       竖向升力变化 δFᵧ
```

从壁面测点向流体一侧外推可能出现负权重。把各测点重构和沿圆周的积分合并，每个方向的力变化可写成 Σ bⱼ δpⱼ。共享同一粒子的所有测点先合并系数，再取绝对值。由于 |δpⱼ|≤1 Pa，力差的上界是 Σ|bⱼ| 乘 1 Pa。令 δpⱼ 取 bⱼ 的符号便达到这个上界。

独立参考使用 NumPy 对带核权重的设计矩阵直接做奇异值分解，求各测点的壁面截距权重。求解器用 PyTorch 的壁面压力重构与圆周积分，分别输入两组达到上界的压力扰动。这里计算冻结几何时的空间敏感性，时间序列中的自然压力波动需要另外测量。

| 拟合方式 | 单测点最大压力放大倍数 | 阻力上界 (N/m) | 实测阻力变化 (N/m) | 升力上界 (N/m) | 实测升力变化 (N/m) |
|---|---:|---:|---:|---:|---:|
| linear | 1.232404 | 0.190148 | 0.190148 | 0.189419 | 0.189419 |
| quadratic_affine | 7.408584 | 0.548202 | 0.548202 | 0.444397 | 0.444397 |

一次拟合的水平力灵敏度为 0.190148 (N/m)/Pa，二次自适应拟合为 0.548202 (N/m)/Pa。两者的最坏扰动方向依各自权重确定。独立压力扰动的符号可以选择，因此该上界不能直接用来估计真实压力噪声的均方根幅值。

## 复现回归

```bash
export PYTHONPATH=.:src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets/fluid-side-quadrature-45s
python benchmarks/xval_fsi2/verify_cylinder_pressure_sensitivity.py "$d" >/tmp/sensitivity.json
diff -u "$d/developed-cylinder-pressure-sensitivity.json" /tmp/sensitivity.json
python -m pytest -q tests/test_cylinder_pressure_sensitivity.py
```

程序逐测点核对 SVD 参考与求解器压力，并按方向核对达到上界的力。检查点重复读入两次，结果逐字节一致。

[逐站秩、放大倍数和独立参考](assets/fluid-side-quadrature-45s/developed-cylinder-pressure-sensitivity.json) · [短窗动态载荷对照](FSI2-DEGREE-ADAPTIVE-CYLINDER.md)

[限制壁面压力放大倍数，会如何改变圆柱阻力？](FSI2-BOUNDED-QUADRATIC-CYLINDER.md)
