# PASS — 独立复核 R2：SPH-2D-SOLITARY-WAVE-CELERITY（m31060 复核 m30970）

**结论（headline）**：PASS。独立复核确认 m30970 的 PASS 判定成立：参考值正确、测量方法符合规格、报告数字系真实计算（对原始数据独立复算至 1e-9 一致）、无造假迹象。集群重跑 cj9463/9464/9465 在跑，用于位级可复现性确认。

## ① 案例介绍（物理背景 / 几何 / 参数表）

2D Boussinesq 孤立波在平底水槽中的传播波速，对标经典一阶 Boussinesq(1871)/Rayleigh(1876) 波速 `c = sqrt(g(H+a))`。

| 参数 | 值 | 说明 |
|---|---|---|
| 静水深 H | 0.1 m | |
| 波幅 a | 0.02 m | a/H = 0.2（有限振幅非线性区）|
| 重力 g | 9.81 m/s² | |
| 参考波速 c_ref | 1.085 m/s | sqrt(9.81×0.12)=1.084988 |
| 容差 rel_tol | 5% | 量：measured_crest_speed vs c_ref |
| 分辨率 H/dx | 16 / 24 / 32 | 收敛阶梯 |
| 波生 | Goring(1979) 活塞 | 闭式行程，sech² 目标波形 |
| 水槽长 | 2.0 m | 末端 0.3 m 海绵层 |
| 探针 | x = 0.4 / 1.0 / 1.6 m | 波速交叉验证 |

**ref 出处**：经典一阶孤立波波速，教科书标准结果（Boussinesq 1871, C.R. Acad. Sci. Paris 72:755-759；Dean & Dalrymple 1991, Water Wave Mechanics, Sec 4.7）。无自由参数。仓内 `src/tensorsph/wave_flume.py:solitary_wave_celerity` 实现的正是 `sqrt(g(depth+height))`。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

独立复核官流程（不信任上轮报告）：
1. **接力**：`git merge --no-edit agent/m30970`（fast-forward 至 ae2d2afa，无冲突）。
2. **参考值独立复算**：直接法 1.084988、Rayleigh 一阶展开 1.08950、KdV 二阶 1.07464，散布 ~1%，确认 c_ref=1.085 正确。
3. **数字真实性复算**：从 `results.json` 的原始 `crest_track`（14 点 t-x 序列）独立做最小二乘斜率，与报告的 3 个 crest-track 波速**逐位一致（1e-9）**；从 `crest_times`+`gauge_positions` 独立复算 3 个 gauge 波速，同样一致。→ 数字系真实计算，非粘贴/硬编码。
4. **造假检查**：`git diff c72f9f0f..033508b4 -- case.json` 为空（ref/容差未动）；grep 全部报告波速/误差值于 run.py 无命中（无硬编码 got）；REL_TOL 读自 case.json（0.05）未覆盖。
5. **重跑**：按 verdict.json 的 repro_cmd 递交集群（t-end 2.5，resolutions 16/24/32），threads 16→64（纯性能，物理不变）以适配 7200s 作业上限。cj9463 在 n330 运行中，cj9464/9465 排队。

**关键判定**：R2（m30970）相对原始 m30919 的唯一代码改动是**新增** crest-tracking 测量并设为主判据。而 `case.json` 的 `params.crest_tracking` 自创建起就写明 `max_eta over x, parabolic fit`——原始实现只做了 gauge 时差法（H/dx=16 得 6.86% 误差 FAIL），R2 是**实现规格已声明的方法**，不是改规格。属合规修复，非造假。

## ③ 参数表

见 ① 表。重跑命令（repro_cmd，threads 调整为 64）：
`PYTHONPATH=src:. python benchmarks/SPH-2D-SOLITARY-WAVE-CELERITY/run.py --H 0.1 --a 0.02 --t-end 2.5 --resolutions {16,24,32} --threads 64`

## ④ 对照表（ref vs got + 误差打勾叉）

主判据 = crest-tracking（规格指定法）；gauge 时差法为交叉验证。

| H/dx | c_ref | crest-track got | 误差 | <5% | gauge got | 误差 |
|---|---|---|---|---|---|---|
| 16 | 1.085 | 1.111252 | 2.42% | ✓ | 1.010590 | 6.86% |
| 24 | 1.085 | 1.102331 | 1.60% | ✓ | 1.051447 | 3.09% |
| 32 | 1.085 | 1.102996 | 1.66% | ✓ | 1.061035 | 2.21% |

**是否 <3%**：主判据 crest-track 在 H/dx=24/32 为 1.60%/1.66%（<3% ✓），H/dx=16 为 2.42%（<3% ✓）。全部 <5% 容差 ✓。gauge 交叉验证在 H/dx=16 超 5%（6.86%），但 gauge 非主判据，且随分辨率单调收敛（6.86→3.09→2.21%）。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **分辨率收敛**：crest-track 1.1113(16)→1.1023(24)→1.1030(32)，收敛至 ~1.10；gauge 1.0106(16)→1.0514(24)→1.0610(32) 单调收敛至 ~1.06。两法**夹逼** c_ref=1.085，符合色散波包物理（crest-track 测包内最大点速度，受前导色散尾偏快；gauge 时差受波形展宽偏慢）。
2. **幅值衰减（敏感性/局限）**：crest 幅值沿程衰减 35–50%（0.020→0.010–0.013），gauge 首末幅值比 0.71–0.77。表明波为色散波包而非纯孤立波，SPH 耗散+色散共同作用。这是物理/数值效应，非造假，但限制了"纯孤立波波速"的解释精度。
3. **参考值多路一致性**：直接法/Rayleigh 一阶/KdV 二阶三路复算散布 ~1%，c_ref 稳健。

## ⑥ 失败模式与工件路径

- **无造假**：ref/容差未动、无硬编码 got、数字对原始数据复算一致。
- **局限**：位级可复现性待集群重跑完成（cj9463/9464/9465）；幅值衰减 35–50% 提示色散波包，crest-track 偏快 ~1.6–2.4%。
- **配置差异（已写明）**：repro_cmd 用 t-end 2.5（规格 suggested_command 为 1.0）——crest-tracking 快照窗 0.8–2.2 s 需要 t-end≥2.25，t-end 1.0 仅 2 个快照不足以拟合斜率，故 2.5 为该方法所必需；threads 64 为纯性能参数。
- **工件**：
  - `benchmarks/SPH-2D-SOLITARY-WAVE-CELERITY/audit.json`（本复核判定）
  - `benchmarks/SPH-2D-SOLITARY-WAVE-CELERITY/gen_review_report.py`（复核报告生成器）
  - 重跑输出（待落盘）：`results_rerun_{16,24,32}.json`
  - 上轮工件：`results.json` / `verdict.json` / `fig_*.png`

**生态摩擦**：集群队列拥塞（递交后排队 ~45 min 才上机）；重跑 3 分辨率在 16 线程下超 7200s 作业上限，需提线程数拆分单分辨率作业。
