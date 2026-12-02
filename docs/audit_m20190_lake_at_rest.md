# 交差审计 m20190 — CASE-SPH-LAKE-AT-REST（TensorSPH·静水湖面守恒）

审计单: m29236（board-audit，owner 2026-11-11 任务榜令：结榜交差，非重做）
被审单: m20190（status=succeeded，auto-approve dev_acceptance，2026-11-14）
锚点: CASE-SPH-LAKE-AT-REST（feature_ledger id=533，status=open）

## 1. 交付物定位（取证）

m20190 的 result 记录 head_commit=NULL、git_status 含未跟踪文件；实际交付由
tp-pusher 固化在本地分支 `agent/m20190` 的提交 `7b825e3c`（"m20190: matured
mission deliverables"，2026-11-14 12:26 UTC），共 4 文件 +719/-1：

| 文件 | 行数 | 内容 |
|---|---|---|
| src/tensorsph/droplet_impact.py | +84 | well-balanced 模式：Config.equilibrium_level、hydrostatic_pressure()、equilibrium_wall_mass()、rhs() 扰动压力 p~=p-p_h |
| benchmarks/case_lake_at_rest/run.py | 156 | 基准运行器（shipped/wb 两模式 × dx=0.025/0.02） |
| benchmarks/case_lake_at_rest/report.json | 371 | 4 算例结果 + 采样序列 |
| docs/case_sph_lake_at_rest.md | 109 | 方法/参数/对照/失败模式文档 |

**交付状态（关键）**：`7b825e3c` 不在 origin/main（`git merge-base --is-ancestor`
= NOT_IN_MAIN），`git ls-remote origin` 无 agent/m20190 分支——交付物只存在于
本地分支，未上 GitHub。main 的 droplet_impact.py 中无 equilibrium_level
（grep 计数 0），即无任何 main 侧调用方。

## 2. 基准裁判（唯一裁判）

- tensor_benchmark_cases：anchor_slug='CASE-SPH-LAKE-AT-REST' **0 行**（全表 190 行，
  2026-12-02 审计时点，psql 只读）。
- tensor_case_pool id=191（SPH-LAKE-AT-REST，静水湖面守恒零速零波动）：
  tol_policy=**机器精度**，status=dispatched（mission 20086，前轮 honest-FAIL）。
- feature_ledger id=533 acceptance：ref=解析恒等，容差=**机器精度**。
- 报告自述判据：pressure drift max|p-p_h|/(rho0 g H) < 1e-10。

## 3. 复现（审计独立执行）

命令（在 7b825e3c 的精确树状态上执行，非 main）：

```
git archive 7b825e3c src benchmarks/case_lake_at_rest | tar -x -C <dir>
cd <dir> && python3 benchmarks/case_lake_at_rest/run.py   # ~7 s, torch 2.7.1 CPU
```

复现值 vs 提交值（pressure_drift_max，逐位一致）：

| mode | dx [m] | 复现 got | 提交 got | 判据 1e-10 |
|---|---|---|---|---|
| shipped | 0.025 | 0.3200194836 | 0.3200194836 | FAIL |
| shipped | 0.020 | 0.2628998160 | 0.2628998160 | FAIL |
| wb | 0.025 | 0.0399739295 | 0.0399739295 | FAIL |
| wb | 0.020 | 0.0388722233 | 0.0388722233 | FAIL |

剔除 wall_seconds 后复现 report.json 与提交 report.json **逐字节等价**
（Python dict 相等=True）。repro_cmd 可执行、确定性成立。

## 4. 验收三件套核验

1. **run_artifacts 文件**：存在（分支提交内），且可复现 ✓
2. **benchmark ref vs got**：ref=解析恒等（u=0, eta=H, p=rho0 g (H-y)）；
   got=3.887%~32.0% 压力漂移，**全部 4 例超出机器精度容差** ✗
3. **repro_cmd 可执行**：✓（审计实跑，~7 s）

## 5. 判级（L0-L5）

- **L2 成立**：真代码输入→计算→输出（well-balanced 扰动压力格式，端到端运行，
  位级可复现），且相对 shipped 模式漂移降 ~8x（32.0%→4.0%）、初始加速度降 ~4x。
- **L3 不成立**：代码未并入 origin/main、未上 GitHub，main 侧零调用方
  （equilibrium_level 在 main 不存在）。
- **L4 不成立**：基准判据（机器精度）4/4 FAIL；tensor_benchmark_cases 无登记行；
  提交内无任何测试文件。
- **L5 不成立**：L4 未过，且无外部实验锚点（本例 ref 为解析恒等，无需实验锚点，
  但基准未过即止）。

**裁定：L2**（与 m16214 审计先例同构：真模块端到端可复现= L2；基准 FAIL +
无登记行 + 无测试 + 未合并 → L3/L4/L5 全拒）。

## 6. 发现（按严重度）

- **F1（blocking，基准未过）**：4/4 算例压力漂移 3.9%~32.0% vs 机器精度 1e-10，
  超容差 8~12 个数量级。mission 标 succeeded 系 dev_acceptance 自动批准，
  与基准判据脱钩。文档自身已 honest-FAIL 声明（docs/case_sph_lake_at_rest.md §6.4），
  诚实性成立，但"成功"标签不成立。
- **F2（high，交付完整性）**：交付物仅在本地分支 agent/m20190，未合并 main、
  未推 GitHub；result.head_commit=NULL。一次工作树回收即全损。
- **F3（medium，登记缺口）**：tensor_benchmark_cases 无本锚点行；
  tensor_case_pool id=191 仍为 dispatched；feature_ledger 533 仍 open。
- **F4（medium，零测试）**：提交内无测试文件，well-balanced 模式无回归护栏。
- **F5（info，后续谱系）**：main 上存在后续谱系 benchmarks/lake_at_rest/
  （m21337/m21507 等，含 tests/data/lake_at_rest 证据通道与 manifest 门），
  与本单交付物（benchmarks/case_lake_at_rest/）是两条线；本单只裁 m20190 交付物。

## 7. 未做（not_run）

- 未重跑 main 侧后续谱系（benchmarks/lake_at_rest/）的完整证据门——超出本单范围。
- 未尝试修复 well-balanced 残余误差（自由面截断带密度不自洽）——非审计职责。
- 未获取 LeVeque 1998 / Adami 2012 原文（本例 ref 为解析恒等，不依赖原文数值）。
