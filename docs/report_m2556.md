# m2556 补报：TensorSPH 毛细波基准（capillary_wave）缺陷修复交付的证据补全与 HEAD 独立复核

| 项 | 值 |
|---|---|
| 补报单 | m31908（owner 常设指令：每个工作都要有论文级进展报告） |
| 原单 | **m2556**（repo=TensorSPH，created 2026-11-03T12:15Z，decided_by=eco_admin，status=succeeded） |
| 原单标题 | `## m2556: TensorSPH Capillary Wave Benchmark Bug Fix` |
| 复核基准 | HEAD = `511ae99045a7448de4b2e5ff4e1faab7d37e9fae`（TensorSPH 工作树 `/root/tp-agent/work/m31908`，分支 agent/m31908） |
| 复核日期 | 2026-12-13 |
| 环境 | Python 3.11.6 / torch 2.7.1 / Linux-6.6.52-1.7.lns23.loongarch64-loongarch64-with-glibc2.38 / threads=4 |
| 复核脚本 | `docs/m2556_backfill_probe.py`（只读探针，不改 src/ 与 benchmarks/ 任何业务代码） |
| 结论一句话 | **m2556 的两份交付物均未入库（无 commit / 无 branch / 无报告），其"已修复两个 bug"的声明在 HEAD 上被证伪：基准仍然跑不起来，且即使补上时间步 API 也产不出频率。原单唯一可复现的检查项是导入测试步长。** |

---

## 0. 补报缘起与"诚实 FAIL"边界

m2556 在平台上的 `result` 记录（原文照录，未改写）：

* `checks`: *"Import test: stable_dt(cfg)=8.13e-05s PASS; Test suite: 15/15 PASS; Full benchmark: NOT RUN (budget)"*
* `on_disk_changes`: `["benchmarks/capillary_wave/run.py", "docs/benchmark_capillary_wave_fix.md"]`
* `changed_files`: `["/root/tp-agent/work/m2556/benchmarks/capillary_wave/run.py", "/root/tp-agent/work/m2556/docs/benchmark_capillary_wave_fix.md"]`
* `evidence.branch = null`，`evidence.head_commit = null`，`git_status = ""` → **交付停留在磁盘，未提交、未合并**

补报时的客观状态（本次逐条查证）：

1. 原工作树 `/root/tp-agent/work/m2556/` **已不存在**（`ls` 报 No such file or directory）→ 原单工件（修复后的 run.py、`docs/benchmark_capillary_wave_fix.md`、任何运行输出）**未留档**。
2. `git log --all --diff-filter=A -- docs/benchmark_capillary_wave_fix.md` **无任何提交**；`git log --all --oneline --grep='2556'` **无任何提交** → 修复从未进入 Git 历史。
3. `benchmarks/capillary_wave/run.py` 在 HEAD 上的最后改动是 `826b3e9b`（m2153，2026-11-03 08:18，早于 m2556 的 12:15）与 `4382e429`（ruff 机械清理）→ **HEAD 上仍是修复前的版本**。
4. 平台无 m2556 报告 → 本单补报（`scenario_key=report-backfill`，`mission_id=2556`）。

原单"Full benchmark: NOT RUN (budget)"属**诚实 FAIL**（预算耗尽未跑全量），本报告保留该结论；但"交付物未提交即被判 succeeded"是流程缺口，本报告不粉饰。

---

## 1. 案例介绍（物理背景 / 几何 / 参数表 / 基准出处）

**物理背景**：单相自由表面上的一条正弦毛细扰动（无重力），在 Lamb (1932)《Hydrodynamics》6th ed., Art. 267 的深水无粘毛细波关系下有解析色散：

$$\omega^2 = \sigma k^3/\rho,\qquad k = 2\pi/\lambda$$

**几何**：二维周期域 `[0, λ] × [0, H]`，界面位于 `y = H/2 + A·sin(2πx/λ)`，`y < interface` 的粒子为流体（`benchmarks/capillary_wave/run.py::make_capillary_wave`）；重力置零以隔离毛细效应；边界 `boundary="clamp"`。

**参数表（由 `run.py` 的 argparse 默认值 + `droplet_impact.Config` 复算，程序化注入）**：

| 量 | 值 | 说明 |
|---|---|---|
| 表面张力 σ | 0.072 N/m | 水–空气 |
| 波长 λ | 0.2 m | 域宽 = λ |
| 初始振幅 A | 0.005 m | kA = 0.157（浅色散区外，属线性区） |
| 粒子间距 dx | 0.005 m | 40 粒子/波长 |
| 池深 H | 0.3 m | 域高 = 0.3 m |
| 密度 ρ0 | 1000 kg/m³ | 水的静止密度 |
| 声速 c | 20 m/s | `Config.sound_speed` |
| 重力 g | 0 m/s² | 纯毛细 |
| Courant 上限 | 0.25 | `cfg.max_courant` |
| 时间步 dt | 8.125000e-05 s | = `stable_dt(cfg)`（复算值，见 §3 表 2） |
| 网格点 | 2400 | 40 × 60，去界面后约半数入流体 |
| 解析 ω_ref | 1.494139 rad/s | √(σk³/ρ) |
| 解析周期 T_ref | 4.205221 s | 2π/ω_ref |

**基准出处**：Lamb, H. (1932). *Hydrodynamics*, 6th ed., Cambridge University Press, Art. 267（深水无粘毛细波）。仓内另有两条同源旁证：`benchmarks/case_capillary_wave_dispersion/ref.py`（有限深双层闭式，mpmath dps=50 求值）与 `docs/case_capillary_wave_dispersion.md`（两相替身算例的生成文档）。

---

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

### 2.1 m2556 原单声称的做法（平台记录，原文）

> "Fixed two bugs in `benchmarks/capillary_wave/run.py` that prevented the capillary wave benchmark from running"

配套交付 `docs/benchmark_capillary_wave_fix.md`。原单的检查口径是：①导入测试能算出时间步；②测试全绿；③全量基准因预算未跑。

### 2.2 本次补报的独立复核做法（不依赖原单工件，反向重建）

由于原单工件未留档，复核改为**从 HEAD 反向重建证据链**，只读探针 `docs/m2556_backfill_probe.py` 分四步：

| 步 | 动作 | 目的 | 是否改业务代码 |
|---|---|---|---|
| P1 | 原样执行 `python benchmarks/capillary_wave/run.py --quick`（子进程） | 基准在 HEAD 上到底能不能跑 | 否 |
| P2 | 用基准自身参数构造 `droplet_impact.Config`，计算 `stable_dt(cfg)` | 复核原单"导入测试 8.13e-05 s" | 否 |
| P3 | **仅在内存中**给 `Config` 补一个 `dt_from_courant → stable_dt` 的 shim，再跑同一 harness | 绕过缺陷 A 后，下一步会发生什么 | 否（进程内 monkeypatch，不落盘） |
| P4 | 用合成序列喂同一 `find_period()`：有符号 vs 取绝对值 vs 短窗 | 把"测频失败"归因到具体机制 | 否 |

**工具链**：Python 3.11.6、torch 2.7.1、Linux-6.6.52-1.7.lns23.loongarch64-loongarch64-with-glibc2.38；OMP/MKL 线程=4；本次本地单次探针耗时约 73 s（1231 步）。产物：`docs/artifacts/m2556_backfill_probe.json`（sha256 = `93d0d1c5218f3a83fc57a60d087bd2bc84c37d0637c16dc8e503a59e4781ac1f`）。

---

## 3. 计算结果（数字表，程序化注入）

### 表 1 —— m2556 声明 vs 本次 HEAD 独立复核（逐项）

| # | m2556 声明 | HEAD 复核实测 | 判定 |
|---|---|---|---|
| 1 | 修复了 `benchmarks/capillary_wave/run.py` 中"阻止基准运行"的两个 bug | HEAD 的 `run.py` 仍存在阻止运行的缺陷；`git log --all` 无 m2556 提交，`docs/benchmark_capillary_wave_fix.md` 在历史中不存在 | ❌ 证伪 |
| 2 | 导入测试 `stable_dt(cfg)=8.13e-05 s` PASS | `stable_dt(cfg)` = 8.125000e-05 s，与声明相对差 0.0615 % | ✅ 可复现 |
| 3 | 测试 15/15 PASS | HEAD 上 `tests/test_capillary_wave.py` = **10 passed**（该文件自 m2153 的 `826b3e9b` 起未变）；"15"的选取口径无留档，不可复现 | ⚠️ 不可复现 |
| 4 | 全量基准 NOT RUN（预算） | 复核确认：即使在 HEAD 上跑，也拿不到频率误差（见缺陷 A/B/C） | ✅ 诚实 FAIL，保留 |
| 5 | 交付 2 个文件 | 磁盘上已随原工作树一起消失（`/root/tp-agent/work/m2556` 不存在） | ❌ 未入库 |

### 表 2 —— 探针 P1/P2/P3 实测

| 项 | 实测值 | 出处 |
|---|---|---|
| P1 退出码 | 1 | 探针 `P1_benchmark_as_shipped` |
| P1 异常 | `AttributeError: 'Config' object has no attribute 'dt_from_courant'`（`run.py:201`，`cfg.dt = cfg.dt_from_courant()`） | 同上（stderr 末行） |
| P1 是否产出频率误差 | 否（崩溃在时间步设置，早于任何积分） | 同上 |
| P2 `stable_dt(cfg)` | 8.125000e-05 s（声明 8.13e-05 s，相对差 0.0615 %） | `P2_import_test_number` |
| P2 步数 / 输出间隔 | 1231 步（0.1 s 窗口）/ 每 24 步采样 | 同上 |
| P3 shim 后 harness | 完成 53 个采样点，**无崩溃** | `P3_shimmed_harness` |
| P3 采样振幅范围 | min = 0.012500 m，max = 0.013655 m | 同上 |
| P3 是否出现符号变化 | 否（`amplitude_signed_values = false`） | 同上 |
| P3 测得周期 | `None`（`period_is_none = true`）→ 频率误差无法计算 | 同上 |
| P3 采样振幅 vs 初始幅值 A | 采样值 0.0125–0.0137 m ≫ A = 0.005 m → 采到的不是波幅而是界面相对中位的最大偏离 | 由上两行推得 |

### 表 3 —— 测频估计器隔离（P4，合成数据，纯数学，不依赖仿真）

| 喂给 `find_period()` 的序列 | 窗口长度 | 窗口/解析周期 | 零穿越数 | 估计出的周期 T_est | 与 T_ref = 4.205221 s 的相对差 |
|---|---|---|---|---|---|
| 有符号余弦 `A·cos(ω_ref·t)` | 5.0 s | 1.189 | 2 | 4.205220870033601 s | 2.2e-16（机器精度） |
| 有符号余弦 | 20.0 s | 4.756 | 10 | 4.205220870033600 s | ≈1e-16 |
| 同一序列取绝对值 | 5.0 s | 1.189 | 0 | **None** | 无法估计 |
| 同一序列取绝对值 | 20.0 s | 4.756 | 0 | **None** | 无法估计 |
| 真实 harness 输出（`track_amplitude`） | 0.1 s | 0.0238 | 0 | **None** | 无法估计 |

结论（可复核的因果链）：`find_period()` 本身在有符号序列上是对的（机器精度复原 T_ref）；它失效的原因是**输入永远非负**——`track_amplitude()` 返回 `float(deviations.abs().max())`，恒 ≥ 0，而 `find_period()` 用 `amplitudes[i-1]*amplitudes[i] < 0` 找零穿越，二者不可能同时成立。

### 表 4 —— 缺陷族（HEAD 现状，缺陷 A/B/C）

| 编号 | 位置 | 机制 | 证据 | 单独修复后能否出频率 |
|---|---|---|---|---|
| A | `benchmarks/capillary_wave/run.py:201` | 调用 `Config.dt_from_courant()`，但 `droplet_impact.Config` 无此方法（该方法只存在于 `DamBreakConfig`/`DamBreak3DConfig`/`SloshingConfig`）；本模块的时间步 API 是 `stable_dt(cfg, max_speed)`（`src/tensorsph/droplet_impact.py:522`） | P1 退出码 1 + AttributeError | 否（还差 B、C） |
| B | `run.py::track_amplitude` / `find_period` | 振幅取 `abs().max()` 恒非负 → 零穿越检测恒不触发 | 表 3（同一估计器在有符号序列上复原到机器精度） | 否（还差 C） |
| C | `run.py` 时间窗设置 | 默认 `--seconds 0.5`、CI `--quick` = 0.2 s，而 T_ref = 4.205221 s → 窗口仅 11.9 %（quick 4.8 %）个周期，物理上不可能观测到完整振荡 | 表 3 第 3/5 行（窗口不足 → 即使有符号也无穿越） | — |

### 表 5 —— 下游已在库的独立证据：这个基准族在 HEAD 上是否"可判级"（读自仓内已提交工件，程序化注入）

| 证据 | 关键数字 | 结论 |
|---|---|---|
| `open_surface_audit.json`（开放自由面审计） | `verdict.grade = WITHHELD`；CSF 假加速度 / 物理恢复加速度 = 24.79×（CSF on 27.51×，CSF off 2.71×，密度重整后仍 16.32×）；噪声/信号 3.77–5.97；0/10 变体满足 Adami 判据 | 基准族**不可判级**（WITHHELD）：CSF 假加速度比波自身恢复加速度大两个数量级，驻波在半个周期内被破坏 |
| `resolution_criterion.json`（分辨率判据阶梯） | `verdict.grade = WITHHELD`；`predeclared.graded_rule = "|d omega|/omega < 3 % AND fit residual < 0.2 AND v_max/(A omega) < 0.1"`；SNR=10 所需 A/dx：ppw=20→19.6, ppw=40→25.9, ppw=80→64.1；最优单元 ppw=20/A=4dx | 预声明规则（3 % 色散 **且** Adami 准入）无任何单元满足 |
| `reproducibility.json`（工件级复现） | `audited_verdict = WITHHELD`；复算 `max_rel_diff = 0.0`，失败数 0 | 工件本身可逐位复现，但**被审计的结论是 WITHHELD** |
| `open_surface_audit.json::harness_at_head` | `status = aborted`，逃逸步 336，`"1 particle(s) left the box at step 336; the case is not a free-surface standing wave any more"` | HEAD 上的 harness 本身会中途逃逸 |

### 表 6 —— 两相替身算例（**已在库**，作为"正确的毛细波基准该长什么样"的对照；读自已提交文档 `docs/case_capillary_wave_dispersion.md`）

| 曲率算子 | ppw | ω_ref [rad/s] | ω_got [rad/s] | 误差 | 刚度比 ± 标准差 | δs 积分 | 判定 |
|---|---|---|---|---|---|---|---|
| mls | 16 | 47.218370 | 46.045062 | -2.48 % | 0.9551 ± 0.1254 | 1.0115 | ✅ |
| mls | 24 | 47.218370 | 45.224510 | -4.22 % | 0.9186 ± 0.0674 | 1.0081 | ✅ |
| mls | 32 | 47.218370 | 47.112077 | -0.23 % | 1.0049 ± 0.1932 | 1.0092 | ✅ |
| mls | 48 | 47.218370 | 46.013341 | -2.55 % | 0.9501 ± 0.0448 | 1.0081 | ✅ |
| mls 阶梯最差 | — | — | — | 4.22 % | — | — | 设计点 ✅ |
| fit_quadratic 阶梯 | 16–48 | — | — | -24.27 % … -17.88 % | 0.5763–0.6807 | — | 对照档（曲率算子偏置） |

两相算例判据实测：`A_design_point_within_tol` = 0.2251 %（True）；`B_resolution_ladder_within_tol` = 4.2226 %（True）；`C_delta_s_integrates_to_one` = 1.0092（True）；`D_sigma_linearity` = 0.0（True）。

---

## 4. 结果图

![m2556 backfill probe](figures/m2556_backfill.png)

* 图 (a)：探针 P3 实测的 `track_amplitude()` 时间序列（0.1 s 窗口）——序列恒为正（min = 0.01250 m），因此 `find_period()` 的零穿越检测在物理上不可能触发；序列幅值远大于初始波幅 A = 0.005 m，说明它测的是界面相对中位的最大偏离，不是波幅。
* 图 (b)：开放自由面审计的初始加速度比 `a_max/(ω²A)`（CSF off / on / on+密度重整）——三者都远超 1.0 的物理线，这是该基准族被判 WITHHELD 的直接原因（数值取自 `open_surface_audit.json`）。
* 图 (c)：分辨率判据阶梯——要达到 10× 信噪比所需的 A/dx 随粒子数/波长急剧上升（ppw=20→19.6, ppw=40→25.9, ppw=80→64.1），三格皆不可判级（数值取自 `resolution_criterion.json`）。

（图中数值全部由 `docs/m2556_report_gen.py` 从上述 JSON 工件读取后绘制，无手抄。）

---

## 5. 注意点与局限

1. **本单不改业务代码**：`benchmarks/capillary_wave/run.py` 与 `src/` 一字未动；修复由后续单独立项（§7 给出可执行清单）。
2. **P3 的 shim 是进程内 monkeypatch**，只为定位"绕过缺陷 A 之后会怎样"，不代表建议的修法；它同时说明缺陷 A 只是表层崩溃点。
3. **P4 的有符号序列检验用 5 s / 20 s 窗口**：基准默认窗口（0.2/0.5 s）根本不足以观测一个周期，所以该检验也顺带证明缺陷 C 是独立于 B 的第三个阻塞点。窗口/周期比是硬算术，不依赖仿真。
4. **"15/15 PASS" 的口径不可复现**：HEAD 上 `tests/test_capillary_wave.py` 只有 10 个测试且全过；原单的 15 可能来自更大的选取范围，但没有任何留档可证。本报告按"不可复现"处理，不判其真伪。
5. **下游工件的时间戳早于本次复核**：表 5/表 6 的数字来自仓内已提交工件（其 `environment.git_head` 分别为 1b67ddbcc6ce 等），代表各自审计当时的 HEAD，不等于本次 HEAD 的重跑结果；本次仅复核了"基准能否跑通/能否出频率"这一层。
6. **适用边界**：本报告的结论限于"m2556 的交付声明是否成立"与"该基准在 HEAD 上的可运行性/可测频性"，不对毛细波物理模型本身作新判定（那属于表 5 引用的两相算例与后续审计的职责范围）。
7. **诚实保留**：m2556 的 "Full benchmark: NOT RUN (budget)" 不被改写为任何形式的成功；本次复核同样**没有**得到该基准的频率误差（因为拿不到频率），故不存在"修复后误差 = x%"的伪造数字。

---

## 6. 误差判定（逐项回答"是否 < 3 %"）

| 关键量 | 基准 | 实测 | 相对误差 | **是否 < 3 %** |
|---|---|---|---|---|
| 时间步 `stable_dt(cfg)` | m2556 声明 8.13e-05 s | 8.125000e-05 s | 0.0615 % | **是** ✅ |
| 毛细波频率误差（m2556） | Lamb Art. 267 ω_ref = 1.494139 rad/s | **未留档**（原单未跑全量基准） | — | **无法回答**（无数据，禁止声称达标） |
| 毛细波频率误差（HEAD 复现） | 同上 | **不存在**：P1 崩溃 / P3 `period_measured = None` | — | **无法回答**（基准当前不可测频） |
| 周期估计器自检（合成有符号序列） | T_ref = 4.205221 s | 4.205220870033601 s（5 s 窗） | 2.2e-16 | **是** ✅（仅证明估计器算法本身正确） |
| CSF 假加速度 / 物理恢复加速度 | 1.0（物理） | 27.51× | +2651 % | **否** ❌（远超 3 %，该基准族 WITHHELD） |
| 噪声/信号比 | ≪ 1（可判级要求） | 3.77–5.97 | +277 % … +497 % | **否** ❌ |
| 两相替身算例设计点频率误差 | ω_ref（有限深双层闭式） | 0.2251 % | 0.2251 % | **是** ✅ |
| 两相替身算例阶梯最差 | 同上 | 4.2226 % | 4.2226 % | **否** ❌（最差格超过 3 %，阶梯判据本身用 10 % 口径） |
| δs 单位质量积分 | 1.0（Brackbill） | 1.0092 | 0.92 % | **是** ✅ |

**总结**：唯一能与基准逐位对上的量化结果是时间步（0.0615 % < 3 %）与合成序列上的估计器自检（机器精度）。m2556 声称交付的"频率误差"**从未产生过**，因此"是否 < 3 %"在原单口径下**无数据可答**；在 HEAD 上**同样无数据可答**（基准不可测频）。任何"m2556 修复后误差达标"的说法都缺乏证据支撑。

---

## 7. 建议的补做清单（下一单可执行，本次未执行）

1. `run.py:201` 改用本模块的时间步 API（`stable_dt(cfg)` 或 `next_dt(cfg, dt, max_speed)`），并同步 `cfg.steps/output_every` 的推导。
2. `track_amplitude` 改为**带符号**的界面位移估计（按 x 分箱取界面粒子相对局部中位的位移，或用颜色场梯度做曲率/位移投影），否则 `find_period` 永远无法工作；同时注意当前采样值 0.0125–0.0137 m ≫ A = 0.005 m 反映的是"最大偏离"而非"波幅"。
3. 观测窗口至少 ≥ 2 个解析周期（T_ref = 4.205221 s → 建议 `--seconds ≥ 8.5`），或改用模态投影（两相算例 `benchmarks/case_capillary_wave_dispersion` 的做法）绕开时间推进。
4. 复现判据：`python benchmarks/capillary_wave/run.py --json-out out.json` 退出码 0 且 `measured.frequency_error` 非空；再按 3 % 口径判级（当前算例族另有物理准入问题，见 §3 表 5，需一并处理或改判两相路线）。
5. 流程侧：交付必须 `git add -A && git commit` 并记录 commit id（m2556 的 `head_commit=null` 是本次补报存在的根因）。

---

## 8. 证据索引

| 证据 | 路径 | sha256 / 说明 |
|---|---|---|
| 探针脚本 | `docs/m2556_backfill_probe.py` | 本单新增（只读） |
| 探针输出 | `docs/artifacts/m2556_backfill_probe.json` | `93d0d1c5218f3a83fc57a60d087bd2bc84c37d0637c16dc8e503a59e4781ac1f` |
| 报告生成器 | `docs/m2556_report_gen.py` | 本单新增（本文件由其生成） |
| 开放自由面审计 | `benchmarks/capillary_wave/open_surface_audit.json` | `100f99802152847a…` |
| 分辨率判据 | `benchmarks/capillary_wave/resolution_criterion.json` | `353c58a69ee01372…` |
| 工件复现记录 | `benchmarks/capillary_wave/reproducibility.json` | `868afbed92c8ab88…` |
| 两相算例文档 | `docs/case_capillary_wave_dispersion.md` | 已提交生成文档（本次只读引用） |
| 平台原单记录 | `GET /api/v1/tensor/missions/2556` | `branch=null`, `head_commit=null` |
| 图 | `docs/figures/m2556_backfill.png` | 本单生成 |

*补报单 m31908；原单 m2556。数字零手抄：由 `docs/m2556_report_gen.py` 从上述工件程序化读取后注入。*
