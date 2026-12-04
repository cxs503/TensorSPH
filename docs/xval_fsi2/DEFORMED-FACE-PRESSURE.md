# 梁伸长或弯曲后，怎样沿当前表面积分压力？

将变形梁的上下表面分别表示为按梁根至梁尖排列的折线。每一段使用当前端点坐标确定法向与长度，在端点间线性插值压力和虚速度。对长度为 L 的一段，两个节点的压力权重分别为 L(2p₀+p₁)/6 和 L(p₀+2p₁)/6，沿外法向反向施加。结果以单位出平面宽度计。

对直梁、伸长弯曲梁及两份 35 s 存档形状，指定上表面压力 12+5x−3y Pa、下表面压力 8+5x−3y Pa。独立用三点高斯积分计算合力、对原点的力矩和一个非刚体虚速度场的功率。对照参考梁长上的梯形法，观察哪种离散能在变形后同时重现三个积分。

这些压力由解析函数给定。完整 FSI2 仿真需要另行检验粒子压力和周期升力。运行相似性算例时可用 --deformed-face-pressure 启用此选项，断点续算会核对选项。

| 几何 | 方法 | 合力误差 (N/m) | 力矩误差 (N) | 虚功率误差 (W/m) |
|---|---|---:|---:|---:|
| straight | 参考梁长 | 4.7296e-14 | 2.7534e-14 | 5.3513e-14 |
| straight | 当前面线段 | 4.4409e-16 | 0 | 2.2204e-16 |
| stretched_curved | 参考梁长 | 0.11934 | 0.06983 | 0.14045 |
| stretched_curved | 当前面线段 | 2.4825e-16 | 2.2204e-16 | 8.8818e-16 |
| fluid-side-mean-35s | 参考梁长 | 0.048726 | 0.011158 | 0.039759 |
| fluid-side-mean-35s | 当前面线段 | 1.1103e-15 | 1.1102e-16 | 6.6613e-16 |
| fluid-side-mean-trapezoid-35s | 参考梁长 | 0.0084925 | 0.0066408 | 0.0070242 |
| fluid-side-mean-trapezoid-35s | 当前面线段 | 4.4431e-16 | 5.5511e-16 | 0 |

```sh
python -m pip install -e .
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_fsi2_deformed_face_pressure.py
python benchmarks/xval_fsi2/verify_deformed_face_pressure.py docs/xval_fsi2/assets/fluid-side-quadrature-45s > /tmp/deformed-pressure.json
cmp /tmp/deformed-pressure.json docs/xval_fsi2/assets/fluid-side-quadrature-45s/deformed-face-pressure.json
```

[参考积分及全部误差](assets/fluid-side-quadrature-45s/deformed-face-pressure.json) · [35 秒存档的工况来源](FLUID-SIDE-QUADRATURE-45S.md)
