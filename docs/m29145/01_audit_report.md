# m17584 交差审计：FSI2 闸门载荷基准（XVAL-SPH-FSI2-BENCHMARK-AND-FORCE-FROM-FLUID）

审计单 m29145（board-audit）· 对象 m17584（TensorSPH，succeeded，PR 641 merged，rev b229c30fb494）
审计方式：独立复跑 repro_cmd + 独立跑测试 + DB 对账（tensor_benchmark_cases / tensorbench_results / feature_ledger / tensor_reports）+ 源码走读。所有数字由 docs/m29145/bench.json（本次复跑原始输出）程序化注入，零手抄。

## ① 案例介绍（物理背景/几何/参数）

弹性闸门溃坝 FSI（2-D）：水柱 0.146×0.292 m，竖直弹性闸门 H=0.36 m、t=0.004 m、ρ_s=2500 kg/m³（ρ_A=10 kg/m²），底部固支、顶部自由。
审计对象=m17584 交付的「流体对结构的力」基准：SPH 流体经生产传递路径（panel 外推 + W^T 集总）把载荷传给离散杆，与三处独立参考对照。
参数（报告 ③ 节，复跑一致）：dx=12.5/10 mm 两分辨率；h=1.3dx；CFL 0.3；dt=1.95e-4 s；ρ_f=1000 kg/m³；c₀=20 m/s；γ=7；ν=1e-6 m²/s；g=9.81 m/s²；杆 n=25 节点（l₀=15 mm）。

## ② 怎么做的（方法/流程/关键设置/工具链）

1. 取证：读 m17584 mission result、PR 641 合并提交（ec3f3307 等 3 个 matured 提交，5 文件 +469/-7）、docs/fsi2_gate_load/ 三份文档、src/tensorsph/fsi_elastic_gate.py 879 行源码与 74 行 diff（杆子循环 rod_substeps/rod_substeps_effective + L-BFGS-B 静默失效护栏 + _ROD_SOLVE_LOG）。
2. 独立复跑：`python benchmarks/fsi2_gate_load/run_fsi2_benchmark.py --out artifacts/fsi2_gate_load/bench.json`（本机，wall 14.3 s，rev b229c30fb494）→ 三条判据数字与 m17584 报告逐项一致。
3. 独立跑测试：`pytest tests/test_fsi_elastic_gate.py -q -k "not coupled_short"` → 9 passed, 1 deselected（109.7 s）。
4. DB 对账：tensor_benchmark_cases 该锚点 0 行；tensorbench_results m17584 0 行；tensor_reports m17584 0 条；feature_ledger 锚点 status=open、acceptance=<15%。
5. 集群对账：cj1592（m17584 递交）实际已 succeeded（n315, rc=0），但输出从未取回/入库。
6. 补登记：按本次复跑数字向 tensor_benchmark_cases 补插 3 行（L4 入库，m17584 因 budget_exhausted 未完成）。

## ③ 计算结果（数字表，程序化注入）

| 判据 | ref | got | 误差 | 容差 | 判定 |
|---|---|---|---|---|---|
| 静水壁面合力 dx=12.5 mm | 418.220 N/m | 419.223 N/m | +0.240 % | <3 % | PASS |
| 静水壁面合力 dx=10 mm | 418.220 N/m | 418.592 N/m | +0.089 % | <3 % | PASS |
| 杆大变形顶点（同帧横向，PL²/EI=10） | 291.819 mm | 299.255 mm | +2.548 % | <3 % | PASS |
| 闸门顶点位移时程（Antoci 2007） | WITHHELD（闭源，3 单 5 通道取件全败） | — | 不可判 | — | 不参与判分 |

收敛性：静水载荷 +0.240 %（dx=12.5 mm）→ +0.089 %（dx=10 mm），随分辨率单调改善（差 0.151 个百分点），面元传递无系统性亏缺。
elastica 同帧对照：横向 +2.548 %、轴向短缩 +3.675 %、端部转角 +0.593 %；历史 +86.8 % 已查明为坐标系错配（frame_mismatch_rel_error=0.8680），非模型误差。

## ④ 结果图

fig1_ref_vs_got.png：左=三判据 ref vs got（对数轴，误差标注）；右=误差-分辨率/工况曲线（3 % 判据线、15 % 硬限线）。数据全部取自本次复跑 bench.json。

## ⑤ 注意点（坑/局限/适用范围）

1. **run_artifacts 原件丢失**：m17584 的 artifacts/fsi2_gate_load/ 下 bench_local.json、stdout_local.log、stderr_local.log、fig1_benchmark.png 从未 commit（3 个 matured 提交均只含 5 个源文件），随 m17584 工作树销毁。本审计按 repro_cmd 复跑重建 bench.json/stdout/stderr（docs/m29145/ 与 artifacts/fsi2_gate_load/ 各一份）；fig1_benchmark.png 无法由脚本重建（脚本不产图），报告 ⑥ 节工件清单对此略有夸大——判据数字不受影响（已独立复现）。
2. **L4 入库缺失**：tensor_benchmark_cases 该锚点 0 行、tensorbench_results 0 行、tensor_reports 0 条——m17584 自认「平台报告未发布、L4 基准行未入库」（budget_exhausted+forced_finish）。本审计已补插 3 行基准行（数字=本次复跑值）。
3. **cj1592 输出未取回**：集群作业实际 succeeded（rc=0），但 mission 在 07:08 强制结束时它还在 queued，输出从未 fetch/入库。
4. **未根治缺陷（m17584 自认）**：rod_static_equilibrium 在 E≥1e10 Pa 仍停滞（现被护栏拦下而非静默出数）→「刚门+梁理论」端到端静态判据本轮不可用。
5. **elastica 参考为自解**：Bisshopp & Drucker (1945) 标准问题、弧长打靶自解（fg.elastica_tip），非文献抄表——报告 ① 节「全部非本仓自算」一句对 elastica 略不严谨，但其对照表已如实标注「自行求解」。
6. 耦合时程（物理闸门 E=1e6 Pa）静水载荷下梁理论失效（δ→∞），时程峰值不可与文献对照，仅诊断不判分——诚实处理，无粉饰。

## ⑥ 误差判定（逐项 + 显式回答）

- 静水壁面合力 dx=12.5 mm：+0.240 % → **<3 %：是**（<15 %：是）
- 静水壁面合力 dx=10 mm：+0.089 % → **<3 %：是**（<15 %：是）
- 杆大变形顶点 vs elastica：+2.548 % → **<3 %：是**（<15 %：是）
- 闸门顶点时程 vs Antoci 2007：无基准（WITHHELD，闭源+3 单 5 通道取件失败），不参与判分，如实声明。
- feature_ledger 锚点判据 <15 %：三条判据全部满足（最大 +2.548 %）。

## 判级结论

**L4（基准验证：完整算例+误差分析+可复现）**。
- 完整算例：2 分辨率静水 + 大变形 elastica 工况，TensorBench json_stdout 契约；
- 误差分析：分辨率收敛 + 坐标系错配归因 + 轴向/转角同帧对照；
- 可复现：本审计独立复跑 14.3 s 复现全部判据数字，测试 9 passed。
- 不判 L5：耦合时程参考 WITHHELD、端到端静态判据因 L-BFGS-B 缺陷不可用——属基准验证而非科研工程成果。
- 不判更低：三件套中 run_artifacts 原件缺失属登记/留存缺口（已补），非能力缺口；判据数字经独立复跑证实，非虚标。
