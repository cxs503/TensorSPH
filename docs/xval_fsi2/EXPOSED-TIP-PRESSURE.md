# 自由端面的压力如何传到弹性梁，加入这项载荷后短时升力如何变化？

Turek–Hron FSI2 的弹性梁有两个侧面和一个厚 0.02 m 的自由端面，根部连接圆柱。对照组在变形后的两个侧面上积分线性压力。实验组另从自由端前方的流体粒子重构端面压力，沿端面在两个角点之间作线性插值，将合力按一致节点载荷分配给梁。两组沿用相同的流体粒子和壁面粒子。

先在直梁和两份 35 s 检查点的变形梁上指定解析压力 p=10+5x−3y，x、y 以米计，p 以 Pa 计。端面内侧的粒子压力另加 1000 Pa；按实际端面法向筛选粒子，对外侧采样作仿射重构。独立三点 Gauss 积分给出每个端点在单位虚位移下对应的载荷。表一列出两个节点的载荷误差合范数，单位 N/m 指单位出平面跨度的力。

再作整圈平衡自检：把侧面和自由端的节点力相加，在固定根部用同一解析压力补上虚拟封口力。散度定理给出的总力为 −A∇p，关于原点的力矩等于截面形心与该总力的叉积。用多边形顶点计算面积 A 和形心。根部封口仅用于这个解析检查，真实重放中根部仍固定在圆柱上。

再用真实流体压力，从同一份 35 s 状态分别推进 240 步。采用 20 mm 粒距、半格固支、Aitken 迭代、密度比 10、Re=100、Ae=1400。此处保持原有侧面压力均值重构，端面也取流体侧核加权平均。侧面基线须重现独立归档。以 ½ρU²D=2 N/m 归一化整体升力，将该短窗的最大值与最小值之差除以 2。

练习：令平直梁端宽 h=0.02 m，端面外法线为 (1,0)，压力处处为 4 Pa。先由面积积分算出单位跨度的水平合力，再按两个线性形函数分配给角点，结果应为每点 −0.04 N/m。最后用表二的升力峰谷复算半幅。这个 0.2496 s 的窗口用于判断载荷改变后的瞬态响应，独立周期半幅参考 4.684 的验收需要稳定长时窗口。

| 几何 | 端面长度 (m) | Gauss 合力 x / y (N/m) | 两节点载荷误差 (N/m) | 封闭合力误差 (N/m) | 封闭力矩误差 (N) |
|---|---:|---:|---:|---:|---:|
| straight | 0.02000 | -0.2480000 / 0.0000000 | 1.39e-17 | 4.77e-16 | 6.59e-17 |
| fluid-side-mean-35s | 0.02000 | -0.2492407 / 0.0144366 | 2.78e-17 | 1.65e-16 | 1.39e-16 |
| fluid-side-mean-trapezoid-35s | 0.02000 | -0.2469245 / 0.0212066 | 3.11e-17 | 1.7e-16 | 3.47e-18 |

| 压力积分面 | 整体升力谷 / 峰 (N/m) | 整体系数半幅 | 梁尖末态横位移 (mm) |
|---|---:|---:|---:|
| 两侧 | -219.20366 / 269.97640 | 122.29502 | 2.7399 |
| 两侧与自由端 | -212.64069 / 204.69195 | 104.33316 | 1.8731 |

```bash
python -m pip install -e . numpy pytest
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets/fluid-side-quadrature-45s
python -m pytest -q tests/test_fsi2_deformed_face_pressure.py
python benchmarks/xval_fsi2/verify_exposed_tip_pressure.py "$d" --check-against "$d/exposed-tip-affine-pressure.json"
python benchmarks/xval_fsi2/compare_deformed_face_pressure_window.py "$d" --compare-tip --check-against "$d/exposed-tip-35s-window.json"
```

[独立 FSI2 参数及参考载荷表](https://github.com/t7saeki/turek-hron/blob/2bff8dfed59de0526e207fdfd94a51056461c718/README.md)

[解析积分与节点误差](assets/fluid-side-quadrature-45s/exposed-tip-affine-pressure.json) · [两条短时轨迹统计](assets/fluid-side-quadrature-45s/exposed-tip-35s-window.json) · [侧面积分对照](DEFORMED-FACE-PRESSURE-WINDOW.md)
