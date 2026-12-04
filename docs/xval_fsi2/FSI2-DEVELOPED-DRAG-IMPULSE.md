# FSI2 圆柱与柔性梁的阻力在参考区间外持续多久？

取粒距 0.02 m、圆柱直径 0.1 m、平均流速 0.2 m/s 的二维 FSI2 算例。从 35.00016 s 的共同检查点出发，计算至 44.99976 s。压力作用于当前变形梁侧，使用梯形积分、半格夹持和反射出口；自由端端面压力关闭。两次计算各有 9615 个接受步，所有历史量逐点一致。前 240 步另与既有的短窗计算核对。

```text
入口 → 圆柱与下游柔性梁 → 出口
        压力阻力 + 黏性阻力 → 整个浸入体的水平力
```

Turek–Hron 原工况的阻力均值与半幅分别为 208.83、73.75 N/m，参考力尺度 50 N/m。保持无量纲系数，在这里以 2 N/m 还原力尺度，得到比较区间 [5.4032, 11.3032] N/m。这两个界限由已发表统计量推导，未对齐参考振动的瞬时相位。[原始论文](https://doi.org/10.1007/3-540-34596-5_15) · [固定版本的参考表](https://github.com/t7saeki/turek-hron/blob/2bff8dfed59de0526e207fdfd94a51056461c718/README.md)

在相邻接受步之间线性插值，只在阻力穿越两个界限时切开区间。积分从首次力记录 35.00120 s 开始。越界冲量取与最近边界的距离对时间的积分，上下越界各报正值。

| 阻力位置 | 持续时间 (s) | 越界冲量 (N·s/m) |
|---|---:|---:|
| 高于上界 | 4.686250 | 129.464551 |
| 区间内 | 0.658893 | 0 |
| 低于下界 | 4.653418 | 144.007724 |

阻力系数均值为 3.453866，比独立参考低 17.30%；半幅达 89.370087，参考半幅为 1.475。梁尖横向半幅为 40.3284 mm，后半窗与前半窗振幅比约为 1.400，未通过平稳性检验。每个接受步的耦合迭代均收敛，物理载荷与振幅仍有实测缺口。

## 复算练习

将原力曲线在上下界截断，再在全部交点上积分。截断冲量加上上越界冲量、减去下越界冲量，应恢复原曲线的有符号冲量。手算时可以先画一条直线从低于阈值 1 N/m 变到高于阈值 1 N/m，历时 1 s。上越界部分是底 0.5 s、高 1 N/m 的三角形，冲量为 0.25 N·s/m。

```bash
export PYTHONPATH=.:src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
a=docs/xval_fsi2/assets/fluid-side-quadrature-45s
python benchmarks/xval_fsi2/verify_fsi2_tip_developed_window.py "$a" --history /tmp/fsi2-side.npz --check-against "$a/exposed-tip-developed-sides.json"
python benchmarks/xval_fsi2/verify_drag_excursion_impulse.py /tmp/fsi2-side.npz "$a/exposed-tip-developed-sides.json" >/tmp/impulse.json
diff -u "$a/developed-side-drag-impulse.json" /tmp/impulse.json
python -m pytest -q tests/test_fsi2_drag_excursion_impulse.py
```

[逐步力与梁尖位移](assets/fluid-side-quadrature-45s/exposed-tip-developed-sides.npz) · [独立验收判据及结果](assets/fluid-side-quadrature-45s/exposed-tip-developed-sides.json)

[原始积分结果](assets/fluid-side-quadrature-45s/developed-side-drag-impulse.json)

[单独比较圆柱压力的两种读数](FSI2-DEVELOPED-CYLINDER-PRESSURE.md)
