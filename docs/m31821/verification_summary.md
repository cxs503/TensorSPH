# m31821 — CASE-SPH-COUETTE-TRANSIENT 验证轮总结（5% 中心线门限）

> 锚点：`CASE-SPH-COUETTE-TRANSIENT`（设计单 m31698 已交付；本单为验证轮）。
> 本文件由验证结果程序化整理，数字来自 `benchmarks/couette_transient/out_m31821/`（零手抄）。

## 结论（决策回答）

**FAIL**（预声明 5% 中心线 u/U 门限，未放宽）。

* **中心线 u/U（same-y，H/dx=16）**：
  | t* | ref（精确） | got（SPH） | 相对误差 | <5% |
  |----|------------|-----------|---------|-----|
  | 0.1 | 0.262756 | 0.239876 | 2.52% | PASS |
  | 0.2 | 0.411566 | 0.395057 | 3.75% | PASS |
  | 0.3 | 0.467040 | 0.444416 | 1.94% | PASS |
  | 0.5 | 0.495422 | 0.421418 | **9.22%** | **FAIL** |
* **t*=0.5 不随分辨率收敛**：same-y 误差 r10=6.17%、r16=9.22%、r24=10.41%、r32=11.37%。
* **H/2 锚定口径更严**：t*=0.1=8.71%、t*=0.5=14.94%（含分箱偏移）。
* **参考值可信**：精确级数经独立 Crank–Nicolson 交叉验证（8 项全过），与规格表 diff 2.7e-07。

## 误差主因

t*=0.5 近稳态剖面存在与 Δx 几乎无关的 S 形残差（近壁滑移 + 中跨偏慢），
是 WCSPH 近壁核截断的已知局限（DELIVERABLE 5.2b 已记录），非迭代未收敛。
R3 修正（FRICTION=2.0）改善 t*≤0.3 壁面剪切，但压低 t*=0.5 中跨速度，使该时刻误差变大。

## 工件

| 工件 | 路径 |
|---|---|
| 验证结果（含逐行剖面、时间历程） | `benchmarks/couette_transient/out_m31821/results.json` |
| 判据（5% 门限） | `benchmarks/couette_transient/out_m31821/verdict.json` |
| 图 | `benchmarks/couette_transient/out_m31821/*.png` |
| 案例规格 | `benchmarks/couette_transient/case.json` |
| 复现脚本 | `benchmarks/couette_transient/run.py` |
| 参考解自检 | `tests/test_couette_transient_series.py` |

## 复现

```
PYTHONPATH=src:. python benchmarks/couette_transient/run.py --resolutions 10 16 24 32 \
    --out benchmarks/couette_transient/out_m31821 --threads 1
python -m pytest tests/test_couette_transient_series.py -q   # 参考解自检（8 项全过）
```
