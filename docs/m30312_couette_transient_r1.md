# m30312 — CASE-SPH-COUETTE-TRANSIENT R1 验证轮（TensorSPH）

## 结论（首词）

**FAIL**：主容差（内部带 L2，t*≥0.2）全部梯级通过（H/dx=16 在 t*=0.2 处 4.06%），
但逐量对照在参考分辨率 H/dx=16 有 2 项超 8% 门限——壁面剪切因子 t*=0.2 偏低 12.6%、
近中线 u/U 在 t*=0.1 偏低 10.1%（同 y 比较）。如实记 FAIL，不修求解器（非本单职责）。

## 做了什么

1. **参考值核对（流程第 0 步）**：6 个参考量全部在代码内求值
   （`benchmarks/couette_transient/run.py:couette_series/flux_exact/shear_factor_exact`），
   与案例规格表逐位一致（0.262756/0.411566/0.467040/0.495422/0.887403/0.722922）。
   级数本身在 `tests/test_couette_transient_series.py` 用独立 Crank–Nicolson 有限差分
   交叉验证（15 项 pytest 全过）。
2. **配置**：新增 `benchmarks/couette_transient/case.json`（案例规格，机器入表）。
3. **跑案例**：全梯级扫描（H/dx=10/16/24/32 + 声速/dt 扫描 + 自由滑移负对照）递交
   计算调度（cj7766，succeeded，torch 2.13.0，确定性可复现）；结果落
   `benchmarks/couette_transient/out/results.json`（零手抄）。
4. **逐量对照**：`make_verdict.py` 从 results.json 程序化生成
   `benchmarks/couette_transient/out/verdict.json`（ref/got/rel_error/tolerance 全表）。
5. **报告**：`publish_report_r1.py` 发布论文级六段报告（API id 28088，含 3 张图）。

## 关键数字（全部来自工件，无手抄）

| 参考量 | ref | got (H/dx=16) | rel_error | ≤8% |
|---|---|---|---|---|
| centreline u/U @t*=0.1 | 0.262756 | 0.210312 | 10.12% | ✗ |
| centreline u/U @t*=0.2 | 0.411566 | 0.371734 | 2.37% | ✓ |
| centreline u/U @t*=0.3 | 0.467040 | 0.438857 | 0.66% | ✓ |
| centreline u/U @t*=0.5 | 0.495422 | 0.439035 | 5.42% | ✓ |
| flux Q/(UH/2) @t*=0.2 | 0.887403 | 0.867827 | 2.21% | ✓ |
| wall-shear factor @t*=0.2 | 0.722922 | 0.631801 | 12.60% | ✗ |

主容差（L2 内部带，t*≥0.2）：H10 6.35–7.43%、H16 4.06–6.33%、H24 3.02–6.78%、
H32 2.24–7.41% —— 全部 <8%（`all_within_rel_tol: true`）。

## 失败模式与下一步建议

- **壁面剪切**：t*=0.2 处 H/dx=16 偏低 12.6%，随分辨率收敛到 H/dx=32 的 5.2%
  （近壁滑移/壁面核分辨率不足）。建议：加 H/dx=40/48 梯级或改壁面剪切读取（同割线）。
- **近中线 t*=0.1**：同 y 比较 10.1%（H/2 锚定 20.0%，因中线 bin 在 y=0.469H）。
  建议：对剖面做 y=H/2 插值后再比，消除 bin 偏移。
- **t*=0.5 中线非单调**：5.4→8.6→9.6%（r16/r24/r32），疑似晚期近壁/中线效应，
  非纯收敛失败。建议：检查 t*=0.5 时刻的稳态残差与粒子排序。

## 生态摩擦（如实记）

- run_compute 不带 stage_dir 时结果不回写本地（fetch 空 tar.gz）；需带
  `stage_dir=/root/tp-agent/work/m30312` 才能取回工件。
- 本地 shell 超时 120s，全梯级扫描（~5–7 min）必须走计算调度。
- knowledge_base.db 无表（开工三查无内容可查）。

## 工件

- `benchmarks/couette_transient/case.json`
- `benchmarks/couette_transient/out/results.json`（全梯级，零手抄）
- `benchmarks/couette_transient/out/verdict.json`（R1 判决）
- `benchmarks/couette_transient/out/*.png`（3 张图：剖面/标量/收敛+场云图）
- `benchmarks/couette_transient/make_verdict.py`、`publish_report_r1.py`
- 报告：API id 28088（mission_id=30312）
