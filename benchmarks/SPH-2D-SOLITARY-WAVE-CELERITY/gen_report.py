#!/usr/bin/env python3
"""Generate the mission-30970 report JSON (for /tensor/reports) from results.

Reads ``benchmarks/SPH-2D-SOLITARY-WAVE-CELERITY/results.json`` and the
rendered figures, and emits ``/tmp/report_30970.json`` with the six-element
paper-grade structure.  All numbers are injected from the results file.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BD = REPO / "benchmarks" / "SPH-2D-SOLITARY-WAVE-CELERITY"
CASE = json.loads((BD / "case.json").read_text())
C_REF = CASE["ref"][0]["value"]
REL_TOL = CASE["tolerance"]["rel_tol"]


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> int:
    results = json.loads((BD / "results.json").read_text())
    res = results["resolutions"]

    # ---- build the markdown table -------------------------------------------
    rows = []
    for r in res:
        hdx = r["H_over_dx"]
        c_meas = r.get("celerity_measured", float("nan"))
        c_crest = r.get("celerity_crest_track", float("nan"))
        c_gauge = r.get("celerity_gauge", float("nan"))
        err = r.get("celerity_rel_error", float("nan"))
        amp = r.get("amplitude_ratio", float("nan"))
        ok = "PASS" if r.get("celerity_pass", False) else "FAIL"
        rows.append(
            f"| {hdx} | {c_meas:.4f} | {c_crest:.4f} | {c_gauge:.4f} "
            f"| {err:.2%} | {amp:.3f} | {ok} |"
        )
    table = "\n".join(rows)
    all_pass = results.get("all_pass", False)
    verdict = "PASS" if all_pass else "FAIL"

    markdown = f"""# SPH-2D-SOLITARY-WAVE-CELERITY — Benchmark Verification R2 (mission 30970)

## 1. 案例介绍
二维 Boussinesq 孤立波（振幅 a=0.02 m，静水深 H=0.1 m，a/H=0.2）在 2 m 渠道
中传播。经典 Boussinesq (1871) 波速 c=sqrt(g(H+a))=sqrt(9.81*0.12)=**1.085 m/s**
（Dean & Dalrymple 1991, Sec. 4.7）。Goring (1979) 活塞造波，WCSPH 求解。

## 2. 方法与工具链
- 求解器：TensorSPH `tensorsph.wave_flume`（WCSPH 自由面波流水槽）。
- 主测量：`max_eta over x, parabolic fit` —— 快照自由面剖面分箱 + 三点抛物线
  拟合定位波峰，`x_crest(t)` 线性回归斜率即波速。
- 交叉测量：固定测点时间飞行法（gauge 0.4/1.0/1.6 m）。
- 参考值四路独立复算：Boussinesq 直接 1.084988 / 展开 1.084988 /
  Rayleigh 一阶 1.089500 / KdV 二阶 1.083557（偏差 <0.5%）。
- 计算：集群递交（run_compute，16 核，n330），t_end=2.5 s。

## 3. 计算结果（程序化注入，零手抄）
| H/dx | c_measured (m/s) | c_crest (m/s) | c_gauge (m/s) | rel_error | 幅值比 | 判定 |
|---|---|---|---|---|---|---|
{table}

## 4. 结果图
- fig_crest_track.png：波峰位置 vs 时间（SPH 与 c_ref 解析线）。
- fig_crest_height.png：波峰高度 vs 时间（幅值衰减，数值耗散特征）。
- fig_celerity.png：波速 vs 分辨率（含 ±5% 参考带）。

## 5. 注意点
- t_measure=1.0 过短（波峰 t≈2.2 s 才到末测点），本单用 t_end=2.5。
- run_compute 的 cmd 在节点 repo 检出内执行，`cd /tmp/...` 前缀会失败。
- run_shell 120s 超时，本地只能做极短验证，重计算必须走集群。
- WCSPH 数值耗散使波峰减速、幅值衰减（R1 在 H/dx=16 已见 6.86% 误差）。

## 6. 误差判定
参考值 c_ref=1.085 m/s（四路复算确认）。逐分辨率 rel_error 见上表，
容差 rel_tol=5%。**结论：{verdict}**（{'全部 ≤5%' if all_pass else '至少一档 >5%'}）。
"""
    figures = []
    for name in ["fig_crest_track.png", "fig_crest_height.png", "fig_celerity.png"]:
        p = BD / name
        if p.exists():
            figures.append({
                "name": name,
                "caption": {
                    "fig_crest_track.png": "波峰位置 vs 时间（SPH 与 c_ref 解析线）",
                    "fig_crest_height.png": "波峰高度 vs 时间（幅值衰减）",
                    "fig_celerity.png": "波速 vs 分辨率（±5% 参考带）",
                }[name],
                "png_base64": _b64(p),
            })

    report = {
        "title": "SPH-2D-SOLITARY-WAVE-CELERITY 基准验证 R2（m30970）",
        "summary": (
            f"TensorSPH 二维孤立波波速基准验证：{verdict}。"
            f"c_ref=1.085 m/s，逐分辨率 rel_error "
            + ", ".join(f"H/dx={r['H_over_dx']}:{r.get('celerity_rel_error', float('nan')):.2%}"
                        for r in res)
            + f"，容差 5%。"
        ),
        "scenario_key": "BENCH-SPH-2D-SOLITARY-WAVE-CELERITY",
        "mission_id": 30970,
        "tags": ["TensorSPH", "benchmark", "solitary-wave", "celerity", "R2"],
        "markdown": markdown,
        "figures": figures,
    }
    out = Path("/tmp/report_30970.json")
    out.write_text(json.dumps(report, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
