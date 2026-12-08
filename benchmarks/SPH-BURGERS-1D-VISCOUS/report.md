# SPH-BURGERS-1D-VISCOUS 基准验证（m30779 · R1）——FAIL

**结论（headline）：FAIL: 4/5 quantities exceed rel_tol=0.05; worst 1622.45% on shock_half_width_x_where_abs_u_0.5U; L2 rel error over [0,0.1] = 156.84%. Root cause: WCSPH solves full NS (with pressure), not the scalar Burgers equation; no periodic-x boundary available.**

## ① 案例介绍（物理背景 / 几何 / 参数）

一维粘性 Burgers 方程 u_t + u u_x = nu·u_xx 的稳态粘性激波剖面，解析解为
tanh 型（Cole-Hopf 变换，Burgers 1948；Whitham《Linear and Nonlinear Waves》
1974 Sec. 4.3）：

    u(x) = -U · tanh(U·x / (2·nu))

该剖面是**标量**平流-扩散方程的精确稳态解：激波中心 u(0)=0，
半宽 x_{1/2} = 2·nu·artanh(0.5)/U，远场 u→∓U。本基准检验 SPH 求解器
"平流+粘性算子平衡"能否复现该剖面并随分辨率收敛。

几何：1D-in-2D 薄通道，x∈[-0.2, 0.2]（周期/反射区间），y∈[-H/2, H/2]。

| 参数 | 值 |
|---|---|
| U | 1.0 m/s |
| nu | 0.01 m²/s |
| rho0 | 1000.0 kg/m³ |
| c0 | 20.0 m/s（Ma = U/c0 = 0.05） |
| 域长 L | 0.4 m |
| 通道高 H | 0.05 m |
| dx（本轮） | 0.005 m（规格阶梯 0.005/0.0025/0.00125） |
| t_end | 0.03 s（规格 2.0 s；本轮取 0.03 s 诊断窗） |
| 粒子数 | 800 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 求解器：仓内生产 WCSPH（`tensorsph.wcsph.solver`，quintic 核，h=1.3dx，
  Tait EOS γ=7，Morris 粘性项系数 nu，leapfrog KDK，CFL=0.25，
  density_calibration 开，alpha_av=beta_av=0，无重力）。
- 边界：y 向 mirror（自由滑移），x 向反射盒（WCSPH **无周期-x 选项**，
  见 ⑤ 摩擦记录）。
- 初值：精确 tanh 剖面（若求解器精确解 Burgers 方程，剖面应保持不变）。
- 流程：`run.py` 一键复现 → 提取 x 速度剖面（y 向平均）→ 逐量对照
  rel_error=|got-ref|/|ref| → 写 results.json / verdict.json。
- 参考值核对：五个 ref 全部按闭式 tanh 独立复算，与 case.json 完全一致
  （u(0.01)=-tanh(0.5)=-0.462117 等），**参考值无误，未做任何改动**。

## ③ 计算结果（数字表，程序化注入自 results.json）

运行：dx=0.005，413 步，t=0.0300 s，
墙钟 66.8 s，max_speed=13.19 m/s
（初值 1.0 m/s 的 13 倍），
max_compression=0.155，L2(u)=2.829
（初值 0.949）。

| 量 | ref | got | rel_error | 判定(≤5%) |
|---|---|---|---|---|
| u(x=0) 冲击中心速度 | 0.000000 | 0.000000 | 0.00% | PASS |
| u(x=0.01) | -0.462117 | 0.146078 | 131.61% | FAIL |
| u(x=0.02) | -0.761594 | 0.333618 | 143.81% | FAIL |
| u(x=0.05) 远场极限 | -0.986614 | 0.713137 | 172.28% | FAIL |
| x_{1/2} 半宽 (|u|=0.5U) | 0.010986 | 0.189231 | 1622.45% | FAIL |

L2 相对误差（区间 [0, 0.1]）：**156.84%**（容差 5%）。

## ④ 结果图

SPH 剖面（红虚线）与精确 tanh（黑实线）对比：速度符号在 x>0 一侧整体翻转
（got 为正、ref 为负），剖面完全脱离 tanh 形状；L2(u) 从 0.949 增长到
2.83，max_speed 放大 13 倍——压力梯度在做功，
这不是标量 Burgers 动力学。

## ⑤ 注意点（坑 / 局限 / 适用范围 / 生态摩擦）

**失败机理（physics_setup 阶段）**：Burgers 方程是标量方程，只有当
(a) 流动严格一维、(b) 压力梯度为零、(c) 无体力时才能从 NS 方程退化得到。
条件 (b) 要求 x 向周期（或无穷）域。WCSPH 只有 dynamic/mirror/none 边界
+ 反射盒，**没有周期-x 边界**：tanh 初值把流体从 x 壁推开 → 近壁密度下降
→ 形成压力梯度 → 流动被加速偏离 Burgers 解（诊断：封闭通道 L2(u)
0.95→3.71@t=0.034；boundary='none' 时 L2(u) 0.95→0.74@t=0.039，
同样远离参考）。两种配置下剖面都不在 tanh 形状上平台化。

**生态摩擦（ECOSYSTEM-GAP）**：生产 WCSPH 缺周期-x 边界，凡需周期-x 的
1D-in-2D 通道基准（本单及后续同类）都无法搭建。`isph_channel` 有周期-x
最小像对搜索但是不可压投影求解器，不适用于可压标量 Burgers 问题。
建议：给 WCSPH 加周期-x 选项（沿 x 最小像对搜索，参照
isph_channel.pair_geometry），或提供专用 1D 标量平流-扩散 SPH 驱动。

**局限**：本轮只跑了 dx=0.005 一档（诊断窗 0.03 s），未跑完整
0.005/0.0025/0.00125 阶梯——因为最粗一档已明确 FAIL 且机理清楚，
更细档只会更贵不会改变结论（honest-FAIL，不烧预算）。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 量 | rel_error | <3%? | <5%(容差)? |
|---|---|---|---|
| u(0) | 0.00% | 是（平凡满足） | 是 |
| u(0.01) | 131.61% | **否** | 否 |
| u(0.02) | 143.81% | **否** | 否 |
| u(0.05) | 172.28% | **否** | 否 |
| x_{1/2} | 1622.45% | **否** | 否 |
| L2[0,0.1] | 156.84% | **否** | 否 |

**总判定：FAIL**（4/5 点量 + L2 全部超差，最劣 1622%）。
未改求解器、未改参考值、未放宽容差。下一步：WCSPH 加周期-x 边界后重跑本单。
