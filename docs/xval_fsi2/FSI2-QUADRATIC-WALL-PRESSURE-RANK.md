# 共线邻居能确定壁面二次压力吗？

FSI2 的曲面压力重构用周围流体粒子估计固壁上的压力。二次多项式在二维有六个系数，即使测点周围有六个邻居，也可能无法确定壁面处的值。例如全部邻居都在离壁 0.7h 的一条直线上时，往压力函数中加入任意倍数的 (x/h−0.7)，邻居读数完全相同，壁面读数却会改变。

```text
壁面测点 A  →  9 个二维分布的邻居，检验二次压力的解析值
壁面测点 B  →  6 个共线邻居，检验独立计算的核加权平均值
壁面测点 C  →  邻域为空，支撑权重与输出压力均为零
```

在无量纲局部坐标 (x,y) 上指定 p=G+3+4x−2y+1.5x²+0.5xy−0.75y² Pa。A 的壁面值为 G+3 Pa。B 的对照值由六个邻居的二维三次样条核权重独立求和。一次调用同时处理三种测点。12 组组合包括单、双精度，0 与 1024 Pa 压力基准，以及 1、1000、10¹³ m 的长度单位；最后一组用于检验固定数值截断对单位的敏感性。

修正后的实现按测点归一化权重，对无量纲的六列设计基计算 Gram 矩阵特征值。最小特征值超过最大特征值乘以 64 倍机器精度时，求解去掉局部均值的压力；其余测点取核平均。这样可使一个缺少二维支撑的测点独立回退。每列误差为相同精度下六组压力基准与长度单位组合的最大绝对偏差。

| 精度 | 测点 | 修正前最大误差 (Pa) | 修正后最大误差 (Pa) |
|---|---|---:|---:|
| float32 | 二维支撑 | 1027 | 0.00012207031 |
| float32 | 共线支撑 | 1030.3967 | 6.2242373e-05 |
| float64 | 二维支撑 | 1027 | 2.2737368e-13 |
| float64 | 共线支撑 | 1030.3966 | 2.2737368e-13 |

在常规 SI、零基准的单精度样例中，二维支撑站的读数由 5.304348 改为 3.000005 Pa；双精度的共线测点由 3.777235 改为 6.396639 Pa。另按既有曲面载荷算例重跑平壁、圆盘和圆柱势流。耦合粒距 20 mm 时，二次重构在 3h 与 5h 厚度流体层上的升力误差分别为 +27.39% 和 +24.23%，仍高于 15% 验收门槛。这里修正的是二次压力重构，已归档 FSI2 动态轨迹采用的线性压力拟合另有对照。

## 复算练习

由 p(0,0) 先写出有完整二维支撑时的解析值，再构造与六个共线邻居完全吻合、但壁面读数不同的两个线性场。用表内最大误差与下面 SI 个例比较，说明为什么要同时记录精度和单位。

```bash
export PYTHONPATH=.:src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_quadratic_pressure_rank.py > /tmp/after.json
diff -u docs/xval_fsi2/assets/quadratic-wall-pressure-rank-after.json /tmp/after.json
git worktree add --detach /tmp/TensorSPH-quadratic-before 945bcd4688e81b2d2af6e2f6c6cdf2e84e379307
PYTHONPATH=/tmp/TensorSPH-quadratic-before/src python benchmarks/xval_fsi2/verify_quadratic_pressure_rank.py > /tmp/before.json
diff -u docs/xval_fsi2/assets/quadratic-wall-pressure-rank-before.json /tmp/before.json
python -m pytest -q tests/test_quadratic_wall_pressure_rank.py tests/test_curved_surface_load.py
```

[曲面制造解与势流升力网格加密](CURVED_SURFACE_LOAD_ADMISSIBILITY.md)

[修正前原始值](assets/quadratic-wall-pressure-rank-before.json) · [修正后原始值](assets/quadratic-wall-pressure-rank-after.json) · [线性拟合的独立测点加密](FSI2-CYLINDER-ANGULAR-SAMPLING.md)

[FSI2 cylinder pressure with degree-adaptive reconstruction](FSI2-DEGREE-ADAPTIVE-CYLINDER.md)
