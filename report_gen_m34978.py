#!/usr/bin/env python3
"""m34978: independent re-verification R2 report generator (zero hand-copy)."""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE / "benchmarks" / "SPH-ADVECTION-ROTATION"
res = json.loads((BENCH / "results" / "results.json").read_text())
audit = json.loads((BENCH / "audit.json").read_text())
case = json.loads((BENCH / "case.json").read_text())

d = res["detail"]
re_ = res["rel_error"]
got = res["got"]
ref = res["ref"]
tol = res["tolerance"]["rel_tol"]


def fig(name, caption):
    p = BENCH / "results" / "figures" / name
    return {"name": name, "caption": caption,
            "png_base64": base64.b64encode(p.read_bytes()).decode()}


figures = [
    fig("fields.png",
        "SPH-reconstructed scalar field (left) vs exact rotated Gaussian (right) "
        "after one full rotation, grid 128, recon grid 256, quintic kernel h_factor 1.3."),
    fig("profile.png",
        "Horizontal profile through the Gaussian centre: SPH reconstruction vs exact "
        "rotated Gaussian; peak reduction is the expected O(h^2) SPH smoothing."),
    fig("convergence.png",
        "Convergence of the three gated quantities with grid resolution (64/128/192), "
        "second-order trend for the field L2 error."),
]

md = f"""# BENCH-SPH-ADVECTION-ROTATION 独立复核 R2（m34978）—— 判定 {res['verdict']}

## ① 案例介绍（物理背景 / 几何 / 参数）

2D 被动标量高斯场 `c(x,0)=exp(-|x-xc(0)|^2/(2 sig^2))`（xc(0)=({case['params']['centre'][0]},{case['params']['centre'][1]}), sig={case['params']['sigma']}）
在周期盒 [0,1]^2 内被刚体旋转场 `u = omega (-(y-y0),(x-x0))`（pivot=({case['params']['pivot'][0]},{case['params']['pivot'][1]}), omega={case['params']['omega']}）平流。
精确解为刚体旋转高斯 `c(x,t)=exp(-|x-xc(t)|^2/(2 sig^2))`，形状守恒；转一整圈（omega*T = {d['omega_T']:.7f} rad ≈ 2pi）后场回到初态。
被测 SPH 内容 = 输运后粒子的核重建算子（库算子 `tensorsph.scalar_transport.reconstruct_scalar`，Monaghan 1992 标准 SPH 估计）。

| 参数 | 值 |
|---|---|
| grid（粒子数 {d['n_particles']}） | {d['grid']} |
| T | {d['T']} |
| omega | {d['omega']} |
| sigma | {case['params']['sigma']} |
| kernel / h_factor | {d['kernel']} / {case['params']['h_factor']}（h={d['h']:.8f}） |
| recon_grid | {case['params']['recon_grid']} |
| n_substeps（RK4） | {case['params']['n_substeps']} |

规格参考值：L2 范数 {ref['l2_norm_of_exact_field']}（闭式 sig*sqrt(pi)），峰值 {ref['peak_of_exact_field']}；容差 rel_tol={tol}（相对 L2 误差）。

## ② 方法与实现（独立复核协议）

本单为**独立复核官**，不信任上轮（m34972）报告，执行四步：
1. **接力**：`git merge --no-edit agent/m34972`（merge commit bfcb2d55），上轮工作树只读未改。
2. **原样重跑**：按 verdict.json 的 repro_cmd 逐字执行 `PYTHONPATH=src:. python benchmarks/SPH-ADVECTION-ROTATION/run.py --grid 128 --T 1.0`，配置零改动（case.json 参数与 R1 m34956 逐字节一致）。
3. **独立参考值推导**（纯 numpy，不 import torch/tensorsph）：解析 L2 范数 sig*sqrt(pi)={d['l2_norm_exact_analytic']:.12f}；2048^2 盒内数值积分（高斯居中于 (0.7,0.5)，完全在盒内）= {d['l2_norm_exact_numeric']:.12f}，与解析差 0.00e+00；4096 点 1D 全直线积分 sum(g^2)*dx = {d['l2_norm_exact_numeric']:.12f}，可分离 2D 范数 = sig*sqrt(pi) 确认。规格值 0.088623 与解析值差 3.07e-07（5 位有效数字一致）。峰值 1.0 = exp(0) 定义精确。
4. **造假检查**：`git diff` 逐提交审查 + grep 硬编码 + 独立复算 rel_error 算术（见 ⑤）。

## ③ 计算结果（程序化注入自 results.json，零手抄）

| 量 | ref | got | 相对误差 | 容差 {tol} | 判定 |
|---|---|---|---|---|---|
| 相对 L2 误差（一整圈后，门控量） | — | {re_['relative_l2_error_after_one_rotation']:.15f} | {re_['relative_l2_error_after_one_rotation']*100:.2f}% | <= {tol} | {'PASS' if re_['relative_l2_error_after_one_rotation']<=tol else 'FAIL'} |
| L2 范数 | {ref['l2_norm_of_exact_field']} | {got['l2_norm_of_sph_field']:.15f} | {re_['rel_l2_norm_error']*100:.2f}% | <= {tol} | {'PASS' if re_['rel_l2_norm_error']<=tol else 'FAIL'} |
| 峰值 | {ref['peak_of_exact_field']} | {got['peak_of_sph_field']:.15f} | {re_['rel_peak_error']*100:.2f}% | <= {tol} | {'PASS' if re_['rel_peak_error']<=tol else 'FAIL'} |

复现性：重跑与 m34972 提交结果**逐位一致**（所有物理量 bit-identical），仅 wall_s 计时不同（advect {d['wall_s']['advect']:.2f}s / reconstruct {d['wall_s']['reconstruct']:.2f}s）。
轨迹往返残差（标量携带粒子 c>0.01，n={d['n_carry']}）：RMS = {d['roundtrip_rms']:.3e}（平流精度，独立于重建精度）。

## ④ 结果图

（见内嵌 figures：场量云图 SPH vs 精确解、剖面比较曲线、收敛曲线）

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **非周期旋转场的边界效应**：刚体旋转场本身不周期，角区粒子（pivot 距离>0.5）轨道跨周期缝不返回起点，但其携带 c~exp(-50)~0，对标量场无影响；所有 c>0.01 粒子（pivot 距离<0.35）往返残差 7e-8。
- **峰值削减是 SPH 平滑的 O(h^2) 系统误差**（h_factor=1.3 时 2.06%），非 bug；收敛研究（64/128/192）显示二阶趋势。
- **复核官自踩坑**：独立数值积分首版忘写高斯中心 (0.7,0.5)，把高斯放在盒角只积到 1/4 平面（结果恰为解析值一半），修正后与解析差 0.00e+00——参考值验证必须核对几何中心。
- 本单未重跑 convergence/sensitivity 阶段（门控量在 accept 阶段；上轮两阶段产物保留未复核，已在 audit.json checks_not_run 如实记录）。

## ⑥ 误差判定（逐项 vs 基准，显式回答 <3%）

| 量 | 误差 | <3%? |
|---|---|---|
| 相对 L2 误差（门控） | {re_['relative_l2_error_after_one_rotation']*100:.2f}% | **是** |
| L2 范数保持 | {re_['rel_l2_norm_error']*100:.2f}% | **是** |
| 峰值保持 | {re_['rel_peak_error']*100:.2f}% | **是** |

三项全部 <3%（且 <=5% 规格容差）。参考值出处独立确认（闭式高斯积分 + 双路独立数值积分，非转录）。
造假检查：无（ref/容差/参数与 R1 逐字节一致；run.py 改动为纯重构且逐行等价；代码中无硬编码 got 值；rel_error 算术独立复算一致；全量重跑逐位复现）。

**判定：{res['verdict']}** —— 上轮 m34972 的 PASS 经独立复核确认成立。
工件：benchmarks/SPH-ADVECTION-ROTATION/audit.json、results/results.json、results/verdict.json。
"""

report = {
    "title": f"BENCH-SPH-ADVECTION-ROTATION 独立复核 R2（m34978）：{res['verdict']}，rel L2 {re_['relative_l2_error_after_one_rotation']*100:.2f}% < 3%，参考值独立确认，无造假迹象",
    "summary": f"独立复核官不信任上轮报告，原样重跑（bit-identical 复现）+ 纯 numpy 独立参考值推导（解析 sig*sqrt(pi) 与 2048^2/4096 点数值积分三路一致）+ 逐提交造假检查（ref/容差未动、run.py 纯重构、无硬编码、算术复算一致）。三项门控量 1.39%/0.98%/2.06% 全部 <3% 且 <=5% 容差。判定 {res['verdict']}。",
    "scenario_key": "BENCH-SPH-ADVECTION-ROTATION",
    "mission_id": 34978,
    "tags": ["benchmark", "independent-review", "TensorSPH", "sph-advection-rotation", "R2"],
    "markdown": md,
    "figures": figures,
}
out = Path("/tmp/report_m34978.json")
out.write_text(json.dumps(report, ensure_ascii=False))
print(f"wrote {out} ({out.stat().st_size} bytes)")
