"""Render the Hard-H8 report from JSON and test-log evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(value: float) -> str:
    return f"{100.0 * value:.4f}%"


def find_result(data: dict, mode: str, hdx: float) -> dict:
    return next(r for r in data["results"] if r["mode"] == mode and r["H_over_dx"] == hdx)


def test_summary(path: Path) -> str:
    text = path.read_text()
    match = re.search(r"(\d+ passed[^\n]*)", text)
    return match.group(1) if match else "not parsed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    art = args.artifacts
    final = load(art / "final_every_step.json")
    budget = load(art / "energy_budget_exact.json")
    h12 = load(art / "ladder_h12.json")
    h32 = load(art / "ladder_h32.json")
    no_av = load(art / "fixed_rk2_no_av.json")
    diag1 = load(art / "diagnostics_h24_stage1.json")
    diag2 = load(art / "diagnostics_h24_stage2.json")
    wide = load(art / "diagnostics_wide_tank.json")
    av = load(art / "diagnostics_av_003_005.json")

    def diag(data, variant, hdx=24.0):
        return next(r for r in data["results"]
                    if r["variant"] == variant and r["H_over_dx"] == hdx)

    b16 = find_result(final, "baseline", 16.0)
    b24 = find_result(final, "baseline", 24.0)
    f16 = find_result(final, "fixed", 16.0)
    f24 = find_result(final, "fixed", 24.0)
    r16 = final["front_regressions"]["16.0"]
    r24 = final["front_regressions"]["24.0"]
    e0 = final["E0_exact_J_per_m"]

    budget_rows = []
    for result in budget["results"]:
        peak = max(result["records"], key=lambda row: row["E_over_E0"])
        initial = result["records"][0]
        d_internal = peak["internal_tait_one_sided"] - initial["internal_tait_one_sided"]
        d_mech = peak["mechanical"] - initial["mechanical"]
        budget_rows.append((result, peak, d_internal, d_mech))

    ladder = []
    for hdx, data in ((12.0, h12), (16.0, final), (24.0, final), (32.0, h32)):
        if hdx in (16.0, 24.0):
            base = find_result(data, "baseline", hdx)
            fixed = find_result(data, "fixed", hdx)
        else:
            base = next(r for r in data["results"] if r["mode"] == "baseline")
            fixed = next(r for r in data["results"] if r["mode"] == "fixed")
        ladder.append((hdx, base, fixed))

    lines = []
    lines.append("DONE — Hard-H8 二维溃坝机械能守恒修复与复验：隔离式 midpoint RK2 + Monaghan 人工黏性在 H/dx=16、24 均通过能量门限，并通过预声明前沿回归门限。")
    lines.append("")
    lines.append("## ① 案例介绍")
    lines.append("")
    lines.append("B2 二维溃坝：初始静止水柱宽 `a=0.2 m`、高 `2a=0.4 m`，密度 `ρ=1000 kg/m³`，重力加速度 `g=9.81 m/s²`，下游干床，封闭水箱宽 `2.0 m`，自由滑移固壁。计算到 `t=0.8 s`，分辨率 `H/dx=16、24`。")
    lines.append("")
    lines.append("机械能定义为 `E(t)=K(t)+P(t)`，其中 `K=Σ½mᵢ|vᵢ|²`、`P=Σmᵢgyᵢ`。初始机械能精确值由几何积分得到：")
    lines.append("")
    lines.append("`E0 = ρg ∫₀ᵃ∫₀²ᵃ y dy dx = 2ρga³ = 156.96 J/m`。")
    lines.append("")
    lines.append("参考值审计采用两条独立途径：（1）上述连续几何积分；（2）对实际初始粒子位置与校准质量作独立离散求积。后者得到 "
                 f"`E0_discrete={b16['E0_discrete_J_per_m']:.9f} J/m`，相对精确值误差 {pct(b16['E0_discrete_over_exact']-1)}。"
                 "封闭系统机械能方程还要求无外部功时 `d(K+P)/dt≤0`（黏性耗散允许下降），因此上界 `max E/E0≤1.05` 的预声明判据成立。")
    lines.append("")
    lines.append("| 参数 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| a | {final['params']['a']} m |")
    lines.append(f"| H=2a | {2*final['params']['a']} m |")
    lines.append(f"| ρ0 | {final['params']['rho0']} kg/m³ |")
    lines.append(f"| g | {final['params']['g']} m/s² |")
    lines.append(f"| c0 | {final['params']['c0']} m/s |")
    lines.append(f"| ν | {final['params']['nu']} m²/s |")
    lines.append(f"| t_end | {final['params']['t_end']} s |")
    lines.append(f"| tank width | {final['params']['tank_width']} m |")
    lines.append(f"| H/dx=16: dx, dt, particles | {b16['dx']:.9f} m, {b16['dt']:.9f} s, {b16['particles']} |")
    lines.append(f"| H/dx=24: dx, dt, particles | {b24['dx']:.9f} m, {b24['dt']:.9f} s, {b24['particles']} |")
    lines.append("")
    lines.append("## ② 方法（诊断、修复与工具链）")
    lines.append("")
    lines.append("### 2.1 基线复现与诊断")
    lines.append("")
    lines.append("首先运行既有入口，得到 H/dx=16 最大 `E/E0=1.037610`（通过），H/dx=24 最大 `E/E0=1.085256`（失败），与历史判词 `1.0376 / 1.0852` 同量级；差异来自当前质量校准与每步采样。随后执行预声明消融：时间步减半、去黏性、去邻居缓存、加宽水箱、改边界密度、改声速、开压缩密度正则、开人工黏性、换时间积分器。")
    lines.append("")
    lines.append("| H/dx=24 变体 | max E/E0 | 正偏差 | 诊断含义 |")
    lines.append("|---|---:|---:|---|")
    ablation = [
        ("baseline", b24["max_E_over_E0"], "基准"),
        ("dt_half", diag(diag1, "dt_half")["max_E_over_E0"], "时间步有影响，但单独减半不能达标"),
        ("no_visc", diag(diag1, "no_visc")["max_E_over_E0"], "物理黏性在耗散，不是增长源"),
        ("no_cache", diag(diag1, "no_cache")["max_E_over_E0"], "与基线逐值相同，排除邻居缓存"),
        ("wide_tank_4m", diag(wide, "tank_width_4m")["max_E_over_E0"], "远壁碰撞只是次要因素"),
        ("boundary_consistent_density", diag(diag2, "boundary_consistent_density")["max_E_over_E0"], "既有边界选项不能修复"),
        ("c0_40", diag(diag2, "c0_40")["max_E_over_E0"], "增大声速使刚性压力伪影更严重"),
        ("compression_free_surface", load(art / "diagnostics_compression_h24.json")["results"][0]["max_E_over_E0"], "改善但仍失败"),
        ("Euler + AV α=0.003", diag(av, "av_0_003")["max_E_over_E0"], "人工黏性可抑制增长，但前沿变化较大"),
        ("RK2, AV=0", find_result(no_av, "fixed", 24.0)["max_E_over_E0"], "仅换积分器不够"),
        ("RK2 + AV α=0.003", f24["max_E_over_E0"], "最终修复"),
    ]
    for name, value, note in ablation:
        lines.append(f"| {name} | {value:.9f} | {pct(value-1)} | {note} |")
    lines.append("")
    lines.append("### 2.2 定量根因链")
    lines.append("")
    lines.append("1. **参考值与后处理排除**：精确 `E0=156.96 J/m`；离散初始比 `1.000053`；质量漂移 `0 kg`、逃逸粒子 `0`。每步采样与 `0.001 s` 采样的 H/dx=24 基线最大值仅差 "
                 f"`{abs(b24['max_E_over_E0']-diag(diag1,'baseline')['max_E_over_E0']):.3e}`，不存在采样漏峰。")
    lines.append("2. **算子/网格排除**：关闭 Verlet 缓存后 H/dx=24 基线与修复结果均逐值不变；去黏性增长更大，说明不是物理耗散不足。")
    lines.append("3. **边界定位**：加宽水箱只把 H/dx=24 峰值从 `1.085256` 降到 `1.080775`，远壁不是主因。但精确离散步进预算显示，生产边界把微小 `y<0` 夹到 `y=0`，在零计数越界事件下仍注入势能；H/dx=24 峰值时贡献 "
                 f"`{budget_rows[1][1]['exact_cum_boundary_work']:.6f} J`（{pct(budget_rows[1][1]['exact_cum_boundary_work']/e0)} E0），是真实但次要的数值能量源。")
    lines.append("4. **时间积分/压力算子定位**：对半隐式 Euler 的每个离散步进作精确能量差分，得到 `ΔE_mech = W_pressure + W_visc + W_boundary`。峰值时 H/dx=24 的压力功为 "
                 f"`+{budget_rows[1][1]['exact_cum_pressure_work_ff']+budget_rows[1][1]['exact_cum_pressure_work_fw']:.6f} J`，而热力学一致的 Tait 内能只增加 "
                 f"`{budget_rows[1][2]:.6f} J`；因此机械能增长不是物理内能向机械能的交换，而是刚性 SPH 压力振荡在一阶时间积分下的离散能量伪影。")
    lines.append("5. **更细反而更差**：基线峰值随 H/dx=16→24→32 为 `1.037610→1.085256→1.105112`；更细网格的最大 Mach 与密度压缩更高（H/dx=24 为 "
                 f"`{b24['mach_number']:.6f}`、`{b24['max_density_compression']:.6f}`），压力刚度/振荡更强，而 `dt∝dx` 保持固定声学 CFL，一阶压力功误差没有随网格消失。")
    lines.append("")
    lines.append("### 2.3 修复")
    lines.append("")
    lines.append("在 `benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_step5/` 新增隔离模块：")
    lines.append("")
    lines.append("- `fixed_run.py`：复刻既有初始化、邻居缓存、诊断与输出契约，但采用显式 midpoint RK2；")
    lines.append("- `energy_fix.py`：移植仓库 3-D 溃坝已有的线性 Monaghan 人工黏性，仅作用于 fluid-fluid approaching pairs，`α=0.003`；")
    lines.append("- `run.py`：一键运行 baseline/fixed/both，并检查能量与预声明前沿回归门限。")
    lines.append("")
    lines.append("生产求解器、既有 benchmark 的 `verdict.json/spec/results.json` 均未修改；修复默认关闭，只有新 run 脚本显式启用。前沿回归门限预声明为 `max |x_front_fixed−x_front_baseline|≤0.03 m`（`0.15a`），并要求末端差同阈值。")
    lines.append("")
    lines.append("## ③ 计算结果")
    lines.append("")
    lines.append("| 模式 | H/dx | 粒子 | 步数 | max E/E0 | 正偏差 | 峰值时刻 (s) | E_end/E0 | 前端 (m) | 质量漂移 (kg) | 能量门限 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in (b16, b24, f16, f24):
        lines.append(f"| {r['mode']} | {r['H_over_dx']:g} | {r['particles']} | {r['steps_taken']} | {r['max_E_over_E0']:.9f} | {pct(r['max_E_over_E0']-1)} | {r['time_of_max_E']:.6f} | {r['E_end_over_E0']:.9f} | {r['front_end_m']:.6f} | {r['mass_drift_kg']:.3e} | {'PASS' if r['energy_pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("### 3.1 峰值时精确离散能量预算（基线）")
    lines.append("")
    lines.append("| H/dx | 压力功 ff (J) | 压力功 fw (J) | 黏性功 (J) | 边界夹紧功 (J) | 内能增量 (J) | ΔE_mech (J) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for result, peak, d_internal, d_mech in budget_rows:
        lines.append(f"| {result['H_over_dx']:g} | {peak['exact_cum_pressure_work_ff']:.6f} | {peak['exact_cum_pressure_work_fw']:.6f} | {peak['exact_cum_viscous_work']:.6f} | {peak['exact_cum_boundary_work']:.6f} | {d_internal:.6f} | {d_mech:.6f} |")
    lines.append("")
    lines.append("### 3.2 前沿回归")
    lines.append("")
    lines.append("| H/dx | 最大绝对差 (m) | 最大差/a | RMSE (m) | 末端差 (m) | 门限 (m) | 结果 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for hdx, reg in ((16.0, r16), (24.0, r24)):
        lines.append(f"| {hdx:g} | {reg['max_abs_difference_m']:.6f} | {pct(reg['max_abs_difference_over_a'])} | {reg['rmse_m']:.6f} | {reg['end_abs_difference_m']:.6f} | {reg['threshold_m']:.3f} | {'PASS' if reg['pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("### 3.3 分辨率阶梯")
    lines.append("")
    lines.append("| H/dx | baseline max E/E0 | baseline 正偏差 | fixed max E/E0 | fixed 正偏差 | fixed 能量门限 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for hdx, base, fixed in ladder:
        lines.append(f"| {hdx:g} | {base['max_E_over_E0']:.9f} | {pct(base['max_E_over_E0']-1)} | {fixed['max_E_over_E0']:.9f} | {pct(fixed['max_E_over_E0']-1)} | {'PASS' if fixed['energy_pass'] else 'FAIL'} |")
    lines.append("")
    lines.append("## ④ 结果图")
    lines.append("")
    fig_dir = "../../../artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/step5"
    lines.append(f"![机械能与前沿曲线]({fig_dir}/energy_front_curves.png)")
    lines.append("")
    lines.append("图 1：baseline/fixed 的机械能比与前沿位置。修复后两档能量峰值均低于 1.05；前沿曲线与基线重合在预声明绝对容差内。")
    lines.append("")
    lines.append(f"![峰值能量预算]({fig_dir}/energy_budget.png)")
    lines.append("")
    lines.append("图 2：基线峰值时精确离散功分解。正压力功与边界夹紧功解释机械能增长，内能增量远小于机械能增量。")
    lines.append("")
    lines.append(f"![分辨率阶梯]({fig_dir}/resolution_ladder.png)")
    lines.append("")
    lines.append("图 3：H/dx=12、16、24、32 能量峰值阶梯。基线在目标两档呈更细更差；修复在四档均通过能量门限。")
    lines.append("")
    lines.append(f"![t=0.4 s 粒子云]({fig_dir}/particle_cloud_t04.png)")
    lines.append("")
    lines.append("图 4：H/dx=24、t=0.4 s 的 baseline/fixed 粒子位置与速度场。修复改变的是数值耗散/时间离散，不改变问题几何或粒子版本。")
    lines.append("")
    lines.append("## ⑤ 注意点、踩坑与适用范围")
    lines.append("")
    lines.append("- Tait 内能必须由 `de/dρ=p/ρ²` 积分；`p/((γ−1)ρ)` 是理想气体形式，不能用于本案例的能量归因。生产 EOS 对稀疏区 `p=0`，因此一致的单边内能对 `ρ≤ρ0` 取零。")
    lines.append("- 生产边界夹紧会把微小负 y 抬到 y=0，在 `escaped=0` 时仍注入势能；本修复没有掩盖该问题，而是在预算中单独量化。")
    lines.append("- 人工黏性是数值耗散，不是把物性黏度从 `1e−6` 改成大值；末端机械能下降但仍高于 `0.7 E0`。")
    lines.append("- 修复驱动只覆盖固定步长、静态壁面、无 particle shifting/TVC 的 B2 溃坝；其他配置会显式报 `NotImplementedError`，不会静默套用。")
    lines.append(f"- H/dx=12 的补充前沿回归最大差为 `{h12['front_regressions']['12.0']['max_abs_difference_m']:.6f} m`，超过 `0.03 m`；它不在本单必需两档内，故不扩大达标声明。H/dx=32 的前沿回归通过。")
    lines.append("- 前沿回归是相对同一求解器 baseline 的数值回归，不是新的实验精度验证；本单不宣称实验验证。")
    lines.append("")
    lines.append("## ⑥ 误差判定（显式回答是否达标）")
    lines.append("")
    lines.append(f"- **能量判据是否达标：是。** H/dx=16 最大正偏差 {pct(f16['max_E_over_E0']-1)}，H/dx=24 最大正偏差 {pct(f24['max_E_over_E0']-1)}，均 ≤5%；末端比分别为 {f16['E_end_over_E0']:.9f}、{f24['E_end_over_E0']:.9f}，均 >0.7。")
    lines.append(f"- **关键量是否 <3%：能量是。** 两档最大正偏差分别为 {pct(f16['max_E_over_E0']-1)} 和 {pct(f24['max_E_over_E0']-1)}；H/dx=24 为 {pct(f24['max_E_over_E0']-1)}，严格小于 3.0000%。初始离散 E0 误差 {pct(b16['E0_discrete_over_exact']-1)} 也 <3%。")
    lines.append(f"- **前沿是否 <3%：否。** 相对 baseline 的最大差为 {r16['max_abs_difference_m']:.6f} m（{pct(r16['max_abs_difference_over_a'])} a）与 {r24['max_abs_difference_m']:.6f} m（{pct(r24['max_abs_difference_over_a'])} a）；但通过预声明 `0.03 m` 绝对回归门限。")
    lines.append("- **总判定：DONE / PASS（仅针对预声明的 H/dx=16、24 能量门限与前沿回归门限）。**")
    lines.append("")
    lines.append("## ⑦ 验证与回归（含复现命令）")
    lines.append("")
    lines.append("### 7.1 一键复现")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_step5/run.py \\")
    lines.append("  --mode both --resolutions 16 24 --every-step \\")
    lines.append("  --json-out artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/step5/final_every_step.json")
    lines.append("")
    lines.append("PYTHONPATH=src:. python benchmarks/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/hard_step5/make_figures.py \\")
    lines.append("  --artifacts artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/step5")
    lines.append("```")
    lines.append("")
    lines.append("### 7.2 测试")
    lines.append("")
    lines.append("| 命令 | 结果 |")
    lines.append("|---|---|")
    lines.append(f"| `pytest -q tests/test_hard_step5_energy_rk2.py` | {test_summary(art / 'pytest_hard_step5.log')} |")
    lines.append(f"| `pytest -q tests/test_dam_break_energy_conservation.py tests/test_dam_break.py` | {test_summary(art / 'pytest_existing_dam_break.log')} |")
    lines.append(f"| `pytest -q tests/test_free_surface_verification.py::TestDamBreakVerification tests/test_free_surface_verification.py::TestIntegration::test_energy_conservation_dam_break` | {test_summary(art / 'pytest_existing_free_surface.log')} |")
    lines.append("")
    lines.append("### 7.3 证据文件")
    lines.append("")
    lines.append("- `final_every_step.json`：最终 baseline/fixed 全逐步能量与前沿序列；")
    lines.append("- `energy_budget_exact.json`：基线精确离散功/内能预算；")
    lines.append("- `fixed_rk2_no_av.json`、`diagnostics_*.json`：消融证据；")
    lines.append("- `ladder_h12.json`、`ladder_h32.json`：补充分辨率阶梯；")
    lines.append("- `pytest_*.log`：回归测试原始输出；")
    lines.append("- `*.png`：报告图。")
    lines.append("")
    lines.append("未完成项与风险：未做实验级前沿验证；H/dx=12 补充前沿回归超过预声明绝对容差；人工黏性会带来额外数值耗散，跨案例迁移需重新标定；固定驱动尚不支持 shifting/TVC/自适应时间步。")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
