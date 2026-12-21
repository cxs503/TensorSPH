# HARD-R1 · SPH-2D-ENERGY-CONSERVATION-DAM-BREAK · GLM-5.3-Flash

**headline: DONE** — 二维溃坝机械能守恒难题修复达标：两档分辨率全程 max E/E0 = 1.0001 ≤ 1.05（基线 r24 = 1.0852 FAIL），E_end/E0 = 0.79/0.85 > 0.7，前沿轨迹相对生产解 L2 = 2.0%、收敛门 0.037 < 0.10 保持通过；修复以 opt-in 补丁模块交付，生产默认路径零改动。

## ① 案例介绍

B2 二维溃坝：宽 a = 0.2 m、高 2a = 0.4 m 的静止水柱在封闭水槽（10a × 0.75 m）内干床释放，t_end = 0.8 s，分辨率 H/dx = 16、24（H = 2a）。ρ0 = 1000 kg/m³、g = 9.81 m/s²、c0 = 20 m/s、ν = 1e-6 m²/s、自由滑移壁面、无密度扩散、symplectic Euler、Courant 0.3。

守恒律：初始静止水柱机械能 E(0) = E_p(0) = ρg·a·(2a)²/2 = **2ρga³ = 156.96 J/m**，不可压缩无粘流动中只耗散不增长。判据（预声明）：全程 max E(t)/E(0) ≤ 1.05 且 E(t_end)/E(0) > 0.7，两档分辨率均须满足。

参考值三条独立途径核对：解析积分 = 156.960000 J/m；32 点 Gauss-Legendre 数值积分 = 156.960000 J/m（相对差 5.4e-16）；基准离散粒子求和 = 156.968369 J/m（相对差 5.3e-5，来自核求和的格点偏差）。参考成立。

## ② 方法（诊断、修复与工具链）

**复现**：生产基线 max E/E0 = r16 1.0376（通过）/ r24 1.0852（FAIL），与历史判词逐位一致。

**诊断**（`hard_glm53/diagnose_budget.py`，逐步机械能收支恒等式）：对 kick-drift 积分格式，采样态 (x_n, v_n) 的机械能增量满足精确恒等式

> dE = dt·(P_ff + P_fw + P_visc) + A1 + A2，A1 = ½dt²Σm|a|² ≥ 0，A2 = dt²g·Σm·a_y

其中 P_ff 为流体-流体压力对功率、P_fw 为壁面对功率（含 apply_boundary 投影项）。r24 全程收支（残差 0.02 J，恒等式闭合）：

| 项 | r16 (J) | r24 (J) | 含义 |
|---|---|---|---|
| P_ff | −22.374 | −26.479 | 压力做功（压缩储能，可逆） |
| P_fw | +5.932 | +12.440 | 壁面做功（含边界投影） |
| A1 | +19.973 | +25.050 | kick 采样伪影（恒正） |
| dE | **+3.132** | **+11.035** | 净增长 |

关键分解（r24）：A1 + P_ff ≈ −1.4 J（辛格式修正自洽抵消），**净增长几乎全部来自 P_fw = +12.44 J**。P_fw 再分解：地板壁对 +24.5 J（声学铃振的支撑反力整流）、左壁 +4.5 J、右壁 −20.4 J（吸收）、**apply_boundary 位置投影 +3.78 J**。探针（`probe_clamp.py`）实测 10521 次钳夹事件（平均 4.3 粒子/步），平均穿透深度 1.3e-4 m（0.008 dx），dPE_b = +3.781 J、dKE_b = 0：粒子穿入地板后被无条件抬回 y=0，势能 m·g·d 凭空创造，速度清零阈值（0.25 dx）从未触发。

**机制结论**：增长是数值伪影，不是物理过程。均匀密度初值（p≡0）不是静水平衡，释放后水柱以 c0/2H ≈ 25 Hz 声铃振，振幅与静水压同量级；壁面支撑反力与边界位置投影把铃振能量整流为单向机械能增长（整流源随分辨率增长：P_fw r16→r24 翻倍，解释"越细越差"）。

**修复**（全部 opt-in，生产默认零改动；`hard_glm53/run_fixed.py` 运行时打补丁）：
1. **能量中性边界投影**（`boundary_neutral.py`）：钳夹抬升的势能增益由被抬粒子自身动能支付（v'² = v² − 2gd，下封底 0），约束做功为零；生产速度清零规则保留。
2. **δ-SPH 密度扩散 δ = 0.1（Antuono 2010 δ⁺ 形式）**：阻尼声学密度铃振（求解器既有实现，基准默认关闭）。
3. **XSPH 速度平滑 ε = 0.01**（Monaghan 1989，`euler_xsph_case.py` 内 faithful 复制的生产循环中每步一次，动量成对守恒）：阻尼速度铃振。

排除并证伪的候选（均有运行证据）：mirror 镜像壁 1.4893、summation 局部弹簧壁 r16 1.1147、时间平滑壁 1.2816、壁压无钳 1.0888、流体无钳 1.9544（拉伸失稳）、有界拉压 −2857 Pa 1.2980、Molteni δ 1.1052、KDK 积分器 1.1006、静水初值 1.0937。

## ③ 计算结果

修复前后（同一判据、同一命令、同一采样协议）：

| H/dx | dx (m) | dt (s) | 步数 | max E/E0 | E_end/E0 | 判定 |
|---|---|---|---|---|---|---|
| 生产 16 | 0.02500 | 4.875e-04 | 1641 | 1.0376 | 1.0200 | PASS |
| 生产 24 | 0.01667 | 3.250e-04 | 2462 | 1.0852 | 1.0704 | FAIL |
| 修复 16 | 0.02500 | 4.875e-04 | 1641 | 1.0001 | 0.7891 | PASS |
| 修复 24 | 0.01667 | 3.250e-04 | 2462 | 1.0001 | 0.8547 | PASS |

修复后相对误差列：max E/E0 相对门限 1.05 的余量 = r16 4.99%、r24 4.99%；E_end/E0 相对下限 0.7 = r16 8.91%、r24 15.47%。质量守恒：mass_drift = 0（两档），逃逸粒子 = 0，Mach = 0.175/0.200 ≤ 0.25。

修复后收支（r24，`budget_fixed.json`）：dE = +6.78 J（生产 +11.04），P_fw 降至 +6.20 J，边界投影严格中性（dPE_b = +3.381 = −dKE_b）。XSPH 把剩余整流源也阻尼掉，最终 max E/E0 = 1.0001。

**前沿位置回归**（`benchmarks/dam_break/run.py`，Martin & Moyce 框架，c0 = 25）：

| 阶梯 | 生产 wall_hit (s) | 修复 wall_hit (s) |
|---|---|---|
| dx = 0.02 | 0.6789 | 0.6989 |
| dx = 0.01 | 0.6689 | 0.6889 |

分辨率收敛 relative-L2（生产 0.0217 / 修复 0.0371，门限 0.10 均通过）；修复细网格前沿 vs 生产细网格前沿 L2 = 0.0197（2.0%），wall_hit 延迟 3.0% —— 阻尼使涌浪略有延迟，轨迹形状与收敛性保持。

## ④ 结果图

![E(t)/E0 production vs fixed](energy_time.png)
图1 两档分辨率 E(t)/E0：生产（r24 超 1.05 门限）vs 修复（全程 ≤1.0001）。

![budget bars](budget_bars.png)
图2 r24 收支恒等式各项：修复后 P_fw 减半、dE 下降，XSPH 阻尼补足剩余。

![front check](front_check.png)
图3 前沿轨迹（dx=0.01）：生产 vs 修复，形状一致、延迟 ~3%。

## ⑤ 注意点、踩坑与适用范围

- **越细越差的根源**是整流源随分辨率增长（压力噪声 ∝ 分辨率），不是某项 O(dt²) 误差——单纯减步长/换高阶积分器（KDK 实测 1.1006）不解决。
- **边界位置投影是隐蔽的单向源**：无条件钳夹 + 速度清零只在超差 0.25 dx 时触发，慢穿透（本例全部事件）只赚 PE 不赔 KE。任何带位置投影的 SPH 边界都有此缺陷，建议上游采纳能量中性钳夹。
- **均匀密度初值不是平衡态**：铃振不可避免（静水初值又引入 17% 内能释放，同样超门限），因此阻尼（δ⁺ + XSPH）是正确方向；Molteni 形式在壁面有偏置，必须用 Antuono 修正形式。
- **XSPH/δ 的代价**：前沿延迟 ~3%、E_end 下降（物理耗散），下限门 0.7 的余量在 r16 为 8.9%——若延长 t_end 需重新核对下限。
- 适用范围：自由滑移湿壁面 + 干床溃坝类 WCSPH 案例；参数（δ=0.1、ε=0.01）在 c0=20、Courant 0.3 下标定，改工况需重扫。
- 本单踩坑：run_fixed 的 elif 分支曾包装生产 run_case 而非 euler_xsph_case（xsph 静默失效，两组数字完全相同才暴露）——猴子补丁必须断言"补丁真的生效"。

## ⑥ 误差判定

| 关键量 | 基准 | 生产 | 修复 | 门限 | 判定 |
|---|---|---|---|---|---|
| max E/E0 (r16) | ≤1.05 | 1.0376 | 1.0001 | 1.05 | PASS（余量 4.99%） |
| max E/E0 (r24) | ≤1.05 | **1.0852** | **1.0001** | 1.05 | 生产 FAIL → 修复 **PASS** |
| E_end/E0 (r16) | >0.70 | 1.0200 | 0.7891 | 0.70 | PASS |
| E_end/E0 (r24) | >0.70 | 1.0704 | 0.8547 | 0.70 | PASS |
| E0 参考值 | 156.96 J/m | — | 三途径一致（≤5.3e-5） | — | PASS |
| 前沿收敛 L2 | ≤0.10 | 0.0217 | 0.0371 | 0.10 | PASS |
| 修复 vs 生产前沿 (dx=0.01) | — | — | L2 = 0.0197 | — | 轨迹保持 |

**显式回答：达标。** 两档分辨率全程 max E/E0 = 1.0001 ≤ 1.05（偏差 0.01% << 3%），E_end/E0 > 0.7，前沿位置结果不破坏（收敛门通过、细网格轨迹 L2 = 2.0%）。

## ⑦ 验证与回归

- 复现命令（生产基线）：
  `PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/run.py --a 0.2 --t-end 0.8 --resolutions 16 24`
- 复现命令（修复后）：
  `PYTHONPATH=src:benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_glm53 python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_glm53/run_fixed.py --a 0.2 --t-end 0.8 --resolutions 16 24 --boundary-fix --density-diffusion 0.1 --density-diffusion-form antuono --xsph 0.01`
- 前沿回归：`... hard_glm53/front_check.py --sizes 0.02,0.01 --seconds 0.8 --xsph 0.01 --boundary-fix --density-diffusion 0.1`
- pytest：`tests/test_hard_glm53_energy_fix.py` 7 项全过（中性钳夹能量学、变体位级恒等控制、xsph=0 位级恒等、xsph 阻尼+质量守恒、参考值双途径、短窗门限冒烟）；既有 `test_dam_break.py` + `test_dam_break_energy_conservation.py` 24 项、`test_dam_break_reference_audit.py` + `test_dam_break_resolution_ladder.py` 30 项全过，无回归。
- 数据/图：`artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/glm53/`（baseline/fixed_final/budget×3/clamp_probe/front×3 JSON + 3 PNG），全部数字程序化注入，零手抄。
- 单档运行 ≤ 30 s CPU（8 线程内），总墙钟远低于 4 h 上限。
