# 交差审计报告：m18941 CASE-SPH-WEDGE-ENTRY-2D（二维楔形体入水砰击压力·第 2 轮）

**审计者**: board-audit (m29125) · **日期**: 2026-12-02 · **对象**: TensorSPH · m18941 · 任务系统状态 succeeded（auto-approve）

## ① 案例介绍
CASE-SPH-WEDGE-ENTRY-2D：30° deadrise 楔形体恒速入水砰击，指标=楔形体表面峰值砰击压力系数 Cp_peak，
基准=Zhao & Faltinsen 1993 (J. Fluid Mech. 246:593, DOI:10.1017/s002211209300028x)，容差 <15%（feature_ledger 总账，status=open）。
m18941=第 2 轮（开源横向调研+方法谱系+预声明实验框架 refine2.py+6 个真实 SPH 成员实测）。

## ② 怎么做的（审计方法）
逐项核验收三件套：(a) 本地工作树 /root/tp-agent/work/m18941 存在性；(b) GitHub 远端分支
（git ls-remote origin 全量比对）；(c) main 与全部本地分支的文件树（git ls-tree/log --all）；
(d) 数据库四表：tensor_benchmark_cases / tensorbench_results / tensor_reports / oss_solutions + feature_ledger；
(e) 自报数值与 m17899 已提交工件（ensemble_dx2mm_c0v20.json / dx4mm）交叉核对。

## ③ 计算结果（取证数字表，全部 SQL/git 溯源，零手抄）
| 核验项 | 结果 | 溯源 |
|---|---|---|
| 工作树 m18941 | 不存在（已回收） | ls: No such file or directory |
| 分支 agent/m18941 | 远端不存在 | git ls-remote origin（仅 m17899 在） |
| refine2.py / make_round2_report.py / test_wedge_round2.py / round2 文档与图 | main 无、任何分支无、从未提交 | git ls-tree -r main + git log --all |
| tensor_benchmark_cases (anchor=CASE-SPH-WEDGE-ENTRY-2D) | 0 行 | psql |
| tensorbench_results (mission=18941) | 0 行 | psql |
| tensor_reports (mission=18941) | 0 行（agent 自认"报告 POST 无调用预算，按未完成登记"） | psql + result JSON |
| oss_solutions (feature_slug=CASE-SPH-WEDGE-ENTRY-2D) | 0 行（选型沉淀缺失） | psql |
| feature_ledger | status=open | psql |
| fail_stage | wall_exhausted+forced_finish | result JSON |
| server_quality_audit | gate_valid=false, key_present=false | result JSON |
| 自报 got | Cp_peak 5.850 (−30.4%) @dx=2mm；10.360 (+23.3%) @dx=4mm（c0/V=20） | result JSON checks 字段 |
| 交叉核对 | m17899 工件 wagner_cp_max=8.4022 / wagner_cp_centre=5.4414 → −30.4% 对应 Wagner 8.40 参考，数值自洽 | git show m17899:docs/artifacts/.../ensemble_dx2mm_c0v20.json |

## ④ 结果图
无图。理由：本单为交差核验（审计）单，未执行任何 SPH 计算；全部证据为数据库行与 git 对象指针，
无场量可绘制。三件套中 run_artifacts 已灭失，无工件可渲染。

## ⑤ 注意点（踩坑/局限）
1. **灭失链**：worktree 回收 + 分支未推 + 未合并 = 第 2 轮全部代码与工件不可恢复；唯一幸存证据是
   tensor_dev_missions.result 的自报 JSON（不可独立复算）。
2. 自报"12 passed / 28 passed"无法复核（test_wedge_round2.py 灭失；test_wedge_entry.py 属 m17899 时代）。
3. cj2061（dx=1mm）工件自认未取回；dx=1mm 聚合与 Richardson 裁决自认未跑。
4. 本审计不重做算例；后续轮次（m21677/m22436/…/m28205 settlement）在 main 上有独立提交链，不在本单范围。

## ⑥ 误差判定
- 基准判据（唯一裁判）：tensor_benchmark_cases 该 anchor **0 行** → 无注册参考值，基准裁判无法放行。
- 自报 got vs 容差 <15%：−30.4% 与 +23.3% **双双超差**（是否 <3%？否，且连 <15% 都不满足）。
- **判定：honest FAIL（L0）**。级别=功能实质：代码灭失不可验证 + 自报数值超差 + 无报告/无基准注册/
  无 tensorbench 结果 → 仅存"调研文档+实验框架"性质的 L0 成果，且文档本体亦灭失，按最低档落表并写明差异。
- verdict 已落 tensor_maturity_verdicts（verdict_by=board-audit, level=0），待 maturity_gate 机器复核。
