# SPH-BURGERS-1D-VISCOUS 基准验证（m30844 · R2）——FAIL

**headline：FAIL: 4/5 quantities exceed rel_tol=0.05; worst 1874.97% on
shock_half_width; L2 rel error over [0,0.1] = 16.00%. Root cause: WCSPH
viscous operator (missing factor-2 VISCOUS_LAPLACIAN_FACTOR) measures
92.4% error vs nu·u_xx on the exact steady profile; particles clump at the
shock and the profile flattens toward u~0.**

## ① 案例介绍（物理背景 / 几何 / 参数）

一维粘性 Burgers 方程 u_t + u·u_x = nu·u_xx 的稳态粘性激波剖面，解析解为
tanh 型（Cole-Hopf 变换，Burgers 1948；Whitham《Linear and Nonlinear Waves》
1974 Sec. 4.3）：

    u(x) = -U · tanh(U·x / (2·nu))

该剖面是**标量**平流-扩散方程的精确稳态解：激波中心 u(0)=0，
半宽 x_{1/2} = 2·nu·artanh(0.5)/U，远场 u→∓U。本基准检验 SPH 求解器
"平流+粘性算子平衡"能否复现该剖面并随分辨率收敛。

几何：1D-in-2D 薄通道，x∈[-0.2, 0.2]（周期），y∈[-H/2, H/2]（周期）。

| 参数 | 值 |
|---|---|
| U | 1.0 m/s |
| nu | 0.01 m²/s |
| rho0 | 1000.0 kg/m³ |
| c0 | 1e-6 m/s（压零，隔离标量算子） |
| 域长 L | 0.4 m |
| 通道高 H | 0.05 m |
| dx 阶梯 | 0.005 / 0.0025 / 0.00125 m |
| t_end | 0.1 s（诊断窗；规格 2.0 s） |
| 粒子数 | 800 / 3200 / 12800 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 求解器：仓内生产 WCSPH（`tensorsph.wcsph.solver`，quintic 核，h=1.3dx，
  Tait EOS γ=7，Morris 粘性项系数 nu，leapfrog KDK，CFL=0.25，
  density_calibration 开，alpha_av=beta_av=0，无重力）。
- 边界：**干净 2D 周期域**（`periodic_box` 同时包 x 与 y，`boundary="none"`
  无墙）——修正 R1 的 mirror+periodic 冲突配置。
- 初值：精确 tanh 剖面（若求解器精确解 Burgers 方程，剖面应保持不变）。
- 流程：`run.py` 一键复现 → ①单次力评估算子核对（visc_acc vs nu·u_xx）
  → ②演化到 t=0.1 → 提取 x 速度剖面（y 向平均）→ 逐量对照
  rel_error=|got-ref|/|ref| → 写 results.json / verdict.json。
- 参考值核对：五个 ref 全部按闭式 tanh 独立复算，与 case.json 完全一致
  （u(0.01)=-tanh(0.5)=-0.462117 等），**参考值无误，未做任何改动**。

## ③ 计算结果（数字表，程序化注入自 results.json）

**算子核对（单次力评估，精确稳态剖面）**：

| dx | 粒子数 | L2_rel_err(visc vs nu·u_xx) |
|---|---|---|
| 0.005 | 800 | 92.45% |
| 0.0025 | 3200 | 97.09% |
| 0.00125 | 12800 | 98.26% |

误差**随分辨率增大**（不收敛）——激波半宽 ~1.1·dx，SPH Laplacian 估计
无法分辨。

**演化（三档分辨率全跑，t≈0.100 s，集群 cj8914 / n315 / 4 核）**：

| dx | 粒子数 | 步数 | u(0.01) got | rel_err | u(0.02) got | rel_err | u(0.05) got | rel_err | x_{1/2} got | rel_err | L2[0,0.1] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.005 | 800 | 190 | -0.249834 | 45.94% | -0.541312 | 28.92% | -0.879115 | 10.90% | -0.195 | 1874.97% | 16.00% |
| 0.0025 | 3200 | 758 | -0.266217 | 42.39% | -0.498091 | 34.60% | -0.882113 | 10.59% | -0.1975 | 1897.72% | 16.10% |
| 0.00125 | 12800 | 3030 | -0.266183 | 42.40% | -0.497274 | 34.71% | -0.876744 | 11.14% | -0.19875 | 1909.10% | 16.41% |

**三档全部 FAIL**（4/5 点量 + L2 超差）。L2 相对误差 ~16% 且**不随分辨率收敛**
（16.00→16.10→16.41%）；max_compression 随分辨率恶化（8.67→12.30→15.95，
粒子在激波中心堆积加剧）。

## ④ 结果图

`profile_comparison.png`：SPH 剖面（红虚线）与精确 tanh（黑实线）对比。
t=0.1 时剖面已明显展平（u(0.01) 从 -0.462 衰减到 -0.250），半宽标记
x_{1/2}=±0.011 处 |u| 已不足 0.5U——激波被粘性算子"抹平"。

## ⑤ 注意点（坑 / 局限 / 适用范围 / 生态摩擦）

**失败机理（solver_capability 阶段）**：
1. **WCSPH 粘性算子未校准**：Morris 形式缺 `VISCOUS_LAPLACIAN_FACTOR=2`
   （`tensorsph.droplet_impact` 带此因子，同分辨率测 3.3%/0.9%）。
   单次力评估在精确稳态剖面上即测 92-98% 误差，且随分辨率增大。
2. **粒子在激波中心堆积**：无压力抵抗收敛（c0→0），粒子向 x=0 汇聚，
   max_compression→8.7，SPH Laplacian 估计进一步退化，剖面展平。
3. R1（m30779）把失败归因于"缺周期-x 边界"——**本单证伪**：求解器
   自带 `periodic_box`，干净周期域下同样 FAIL；真正根因是粘性算子
   未校准 + 粒子堆积。

**生态摩擦（ECOSYSTEM-GAP）**：生产 WCSPH 粘性算子未按标量 Laplacian
校准（缺因子 2）；即使算子正确，Lagrangian 粒子在无压标量激波下堆积
也会退化 SPH 估计。建议：(a) 给 WCSPH 粘性项补因子-2 校准后重测；
(b) 为标量平流-扩散基准提供带粒子正则化（shifting/transport velocity）
的专用 1D SPH 驱动。

**局限**：本轮 t_end=0.1（诊断窗），未跑满规格 2.0 s——因最粗档已明确
FAIL 且机理清楚（展平单调），更长时间只会更远离参考（honest-FAIL，
不烧预算）。dx=0.0025/0.00125 的完整演化由集群作业 cj8914 补跑。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 量 | rel_error (dx=0.005) | <3%? | <5%(容差)? |
|---|---|---|---|
| u(0) | 0.00% | 是（平凡满足） | 是 |
| u(0.01) | 45.94% | **否** | 否 |
| u(0.02) | 28.92% | **否** | 否 |
| u(0.05) | 10.90% | **否** | 否 |
| x_{1/2} | 1874.97% | **否** | 否 |
| L2[0,0.1] | 16.00% | **否** | 否 |

**总判定：FAIL**（三档分辨率 4/5 点量 + L2 全部超差，最劣 1875-1909%；
L2 不随分辨率收敛，16.0→16.4%）。
未改求解器、未改参考值、未放宽容差。下一步：WCSPH 粘性项补因子-2
校准 + 粒子正则化后重跑本单。
