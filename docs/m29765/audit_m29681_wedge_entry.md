# 交差审计：m29681 CASE-SPH-WEDGE-ENTRY-2D（二维楔形体入水砰击压力）

**审计单**: m29765（board-audit）· **被审计**: m29681（succeeded，返修轮 6）· **仓**: TensorSPH
**基准裁判**: tensor_benchmark_cases anchor_slug='CASE-SPH-WEDGE-ENTRY-2D'
**审计时间**: 2026-12-03 · **审计人**: board-audit（独立复跑，非自述采信）

## 1. 基准判据（唯一裁判，DB 直读）

| 项 | 值 |
|---|---|
| case_name | 2D wedge water-entry slamming pressure (30 deg deadrise, constant velocity) |
| metric | peak slamming pressure coefficient Cp = p/(0.5 rho V^2) on wetted wedge surface |
| tolerance | <15% |

## 2. 验收三件套核验（逐项独立取证）

### 2.1 run_artifacts 文件 —— ✅ 真存在

- `docs/artifacts/case_sph_wedge_entry_2d_ladder/ladder_closure.json`：4 网格梯子
  （dx4/2/1/0.5mm），dx1mm `obs_peak=6.804966366578175`、`judgeable=True`
- `docs/artifacts/case_sph_wedge_entry_2d_ladder_bandfix/ladder_closure.json`：
  dx2mm 新跑 `obs_peak=6.29139723131201`
- `docs/artifacts/case_sph_wedge_entry_2d_ensemble/ensemble_dx{4,2,1,0.5}mm_c0v20.json`
- `docs/m29681/fig_peak_vs_reference.png`（78 KB，报告图 1）
- 报告数字与工件 JSON 逐项一致（零手抄核验通过）：
  10.041483876237576→10.041；6.070821030113392→6.071；6.804966366578175→6.805；
  8.984200407341307→8.984；6.29139723131201→6.291

### 2.2 benchmark ref vs got —— ✅ 容差内

基准值 6.92（q=ρV²/2 归一）：Zhao & Faltinsen 1993 JFM 246:593（DOI
10.1017/S002211209300028X，闭架）经 Jain et al. 2022 JFM 934 A26 Table 1 COM 列
（开放获取、同行评审）登记，provenance 记录于
`benchmarks/case_sph_wedge_entry_2d/refs.json`（provenance_tier=
secondary_open_access_table，未冒充原文数值）。Wagner 闭式解 Cp_max=8.40 为
机器可核验解析锚（`src/tensorsph/wedge_entry.py` 推导+测试）。

| 网格 | got（工件 JSON） | vs ref 6.92 | 容差 <15% |
|---|---|---|---|
| dx=1mm | 6.80497 | **−1.66%** | ✅ PASS |
| dx=2mm（新跑） | 6.29140 | **−9.08%** | ✅ PASS |
| dx=4mm | 10.04148 | +45.1% | ✗（粗网格欠分辨，报告如实标注） |
| dx=0.5mm | 8.98420 | +29.8% | ✗（最细网格噪声放大，报告如实标注） |

判据统计量 `by_frames[61].resolution_band.peak_median` 为 `ladder_closure.py`
预声明；dx=1mm 为唯一 judgeable 网格（estimator spread 门控），报告未越门取数。

### 2.3 repro_cmd 可执行 —— ✅ 审计人独立复跑

- `PYTHONPATH=src python3 -m tensorsph --case wedge_entry --quick`
  → **exit 0**，13.2 s，输出 `cp_centre=5.021 (Wagner 5.441, err 7.7%)`、
  `cp_max_footprint=20.267 (Z&F/Jain 6.920, err 192.9%)`（footprint 字面最大
  超差为已知核平均抹平行为，报告⑤已声明，非判据统计量）
- 机器判据测试（审计人复跑）：
  - `tests/test_case_sph_wedge_entry_2d_acceptance.py` → **25 passed**（3.79 s）
  - `tests/test_case_sph_wedge_entry_2d.py` + `tests/test_wedge_entry.py` →
    **41 passed, 1 skipped**（9.35 s）

## 3. 报告六段核验（tensor_reports id=26958）

① 案例介绍（物理背景/几何/参数表，无量纲数完整）✅
② 怎么做的（WCSPH 方法/格式出处/关键代码指针/工具链）✅
③ 计算结果（数字表，程序化注入，与工件一致）✅
④ 结果图（fig_peak_vs_reference.png：峰值 Cp 随 dx + 基准线 + ±15% 容差带）✅
⑤ 注意点（峰值尖锐局部量/收敛非单调/Z&F 闭架 provenance/前轮教训）✅
⑥ 误差判定（逐项打勾打叉 + 显式回答 <3%：dx1mm −1.7% <3% 强带达标）✅

## 4. 判级

**L4（基准验证）**：完整算例（4 分辨率网格梯子 + 61 帧池化估计）+ 误差分析
（vs Z&F 基准与 Wagner 解析锚双参照、收敛非单调归因）+ 可复现（repro_cmd
审计复跑 exit 0、验收测试 66 passed、工件已提交）。
- 含 L2 实质：`src/tensorsph/wedge_entry.py` 真代码（输入→计算→输出）
- 含 L3 实质：`python -m tensorsph --case wedge_entry` 主求解器 CLI 集成（审计复跑验证）
- 未达 L5：属既有 WCSPH 求解器的基准验证算例，无新物理/新方法贡献

## 5. 落表

`tensor_maturity_verdicts` id=1151：repo=TensorSPH, scope='m29681
CASE-SPH-WEDGE-ENTRY-2D', mission_id=29765, level=4, verdict_by=board-audit，
evidence 八键全填真实指针（impl_files/entry/run_artifacts/tests/
integration_callers/benchmark/repro_cmd/external_anchor）。
maturity_gate 自动裁定（confirmed=消账 / reopened=返修）。

## 6. 审计结论

**交差成立**。基准判据（<15%）由 dx=1mm（−1.66%）与 dx=2mm（−9.08%）双网格
满足；三件套全部独立取证通过；报告六段齐全、数字零手抄、honest 标注超差网格
未粉饰。判级 L4，verdict 已落表。
