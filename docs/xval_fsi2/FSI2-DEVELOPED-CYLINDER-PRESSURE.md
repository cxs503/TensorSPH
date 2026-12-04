# 同一流场上的两种圆柱表面压力读数

FSI2 通道中的固定圆柱直径 0.1 m，下游接柔性梁。粒距 0.02 m、平均来流 0.2 m/s，压力分别在变形梁的两侧积分。从 35 s 共同检查点取 240 个接受步，首次力记录在 35.00120 s，末次在 35.24976 s。强耦合求解器开启 `record_cylinder_pressure=True` 时逐步输出同一批圆柱流体邻居给出的核平均压力合力、线性拟合压力合力以及覆盖率。每步的梁面力和总黏性力加入各自圆柱压力合力，除以 2 N/m 得到整体力系数。

```text
圆柱表面 ← 周围流体粒子的压力
           ├─ 核平均
           └─ 局部线性拟合
两条通路共用梁的压力和全体黏性力
```

| 分量 | 圆柱压力算法 | 圆柱力均值 (N/m) | 圆柱力半幅 (N/m) | 整体力系数均值 | 整体力系数半幅 |
|---|---|---:|---:|---:|---:|
| 阻力 | 核平均 | -0.302690 | 95.148049 | 0.358893 | 44.946893 |
| 阻力 | 线性拟合 | -0.254010 | 89.526463 | 0.383233 | 42.140461 |
| 升力 | 核平均 | -0.721518 | 96.973765 | 3.867556 | 120.138309 |
| 升力 | 线性拟合 | 0.110070 | 93.983353 | 4.283350 | 122.295017 |

两种圆柱力读数的逐步 RMS 差为阻力 10.378592 N/m、升力 5.879423 N/m。最小圆柱表面邻居覆盖率为 100.00%。原有耦合历史的每个通道均与独立 9615 步轨迹的前 240 步逐项吻合。发表参考给出的整周期阻力系数均值和半幅为 4.1766、1.475；这一短窗用于在完全相同的状态上分解观测差异，整周期验收仍需足够长且平稳的振荡。[独立参考表](https://github.com/t7saeki/turek-hron/blob/2bff8dfed59de0526e207fdfd94a51056461c718/README.md)

## 动手复算

整体系数均值之差应等于圆柱压力均值之差除以力尺度，因为其他载荷在同一接受步上相同。用表中的均值逐项检验，再解释半幅为何需要先相加逐步力再求极值。

```bash
export PYTHONPATH=.:src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
a=docs/xval_fsi2/assets/fluid-side-quadrature-45s
python benchmarks/xval_fsi2/verify_developed_cylinder_pressure.py "$a" > /tmp/arms.json
diff -u "$a/developed-cylinder-pressure-arms.json" /tmp/arms.json
python -m pytest -q tests/test_fsi2_body_force_strong.py
```

[完整读数](assets/fluid-side-quadrature-45s/developed-cylinder-pressure-arms.json) · [9615 步全窗的阻力越界冲量](FSI2-DEVELOPED-DRAG-IMPULSE.md)

[圆柱压力占总阻力方差多少，圆周测点是否足够？](FSI2-CYLINDER-ANGULAR-SAMPLING.md)
