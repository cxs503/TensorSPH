# 从同一已发展流场出发，自由端压力会改变 35–45 秒的周期响应吗？

从归档的 35 s 检查点恢复全部流体粒子、梁节点及速度、入口余量和 Aitken 松弛系数。检查点源自半格固支和参考梁长梯形积分。两条分支都从此时改用变形后侧面线段压力积分，其中一条另加入自由端压力。两条分支的前 240 步须恢复独立短窗归档的升力峰谷、梁升力半幅、末态位移和时钟。

粒距 0.02 m，密度比 10，Re=100，Ae=1400。以 ρ=1000 kg/m³、U=0.2 m/s 和 D=0.1 m 得系数参考量 ½ρU²D=2 N/m。每个升力采样先将压力与黏性力相加，取窗口内最大和最小值的半差，再除以该参考量。Turek–Hron 的独立整体系数半幅为 4.684，梁尖横向半幅参考为 80.60 mm。

评分使用检查点之后的实际接受步。根据横向位移的幅值稳定性、周期范围、周期数和梁面净距判断窗口是否可与文献周期响应直接比较。对暂缓的窗口保留量测值和原因。逐步原始通道保存在同目录的 NPZ 内。

练习：读取 t、body_lift_fit 和 lift_viscous，逐步相加后取极差并除以 4，核对表中的升力系数半幅；再由 tip_y 极差乘以 500 得梁尖半幅（毫米）。用周期性记录解释这两项测量是否足以通过独立周期参考的验收。

| 端面 | 末时 (s) | 接受步 | 整体升力系数半幅 | 梁尖半幅 (mm) | 周期判据 |
|---|---:|---:|---:|---:|---|
| 无 | 44.99976 | 9615 | 131.560437 | 40.32840 | withheld |
| 有 | 44.99976 | 9615 | 148.423123 | 42.14685 | withheld |

```bash
python -m pip install -e . numpy
export PYTHONPATH=src:benchmarks/xval_fsi2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/xval_fsi2/assets/fluid-side-quadrature-45s
python benchmarks/xval_fsi2/verify_fsi2_tip_developed_window.py "$d" --history /tmp/sides-history.npz --check-against "$d/exposed-tip-developed-sides.json"
python benchmarks/xval_fsi2/verify_fsi2_tip_developed_window.py "$d" --with-tip --history /tmp/tip-history.npz --check-against "$d/exposed-tip-developed-tip.json"
```

[独立 FSI2 参数及参考载荷表](https://github.com/t7saeki/turek-hron/blob/2bff8dfed59de0526e207fdfd94a51056461c718/README.md)

[解析端面力和独立起步复验](EXPOSED-TIP-PRESSURE.md) · [exposed-tip-developed-sides.npz](assets/fluid-side-quadrature-45s/exposed-tip-developed-sides.npz) · [exposed-tip-developed-sides.json](assets/fluid-side-quadrature-45s/exposed-tip-developed-sides.json) · [exposed-tip-developed-tip.npz](assets/fluid-side-quadrature-45s/exposed-tip-developed-tip.npz) · [exposed-tip-developed-tip.json](assets/fluid-side-quadrature-45s/exposed-tip-developed-tip.json)

[为什么梁尖振幅增大时，流体对梁做的净功反而减小？](DEVELOPED-TIP-WORK.md)
