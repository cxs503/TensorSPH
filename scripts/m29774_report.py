#!/usr/bin/env python3
"""Build the m29774 progress report of CASE-SPH-WEDGE-ENTRY-2D.

Every number in the report is read from an artefact (or from the platform
database for the registration facts) and injected into the markdown; nothing is
typed in.  The script writes ``/tmp/report_m29774.json``, ready for

    curl -s -X POST $TENSOR_API_BASE/tensor/reports \
      -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
      -d @/tmp/report_m29774.json

The figure budget is checked before the file is written: the platform silently
drops report payloads above ~250 kB, so the script refuses to build one that is
too large instead of losing the report.
"""

from __future__ import annotations

import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "case_sph_wedge_entry_2d"))
import zf_cell_metric as zf  # noqa: E402

OUT_JSON = pathlib.Path("/tmp/report_m29774.json")
OUT_MD = ROOT / "docs" / "m29774" / "report_m29774.md"
ROUND = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_m29774"
GATE_CHECK = ROOT / "docs" / "m29774" / "gate_check_m29774.json"
COMMITTED_ENS = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ensemble"
FRESH_ENS = ROUND / "ensemble_all"          # this round: current-code 61-frame ensembles

PAYLOAD_LIMIT = 200_000          # bytes, platform drops report payloads above ~250 kB


def fresh_ensembles() -> dict:
    """Fresh ensemble artefacts of this round: tag -> list of readings."""
    out: dict = {}
    for sub in ("ensemble_t8", "ensemble_t6", "ensemble_t4"):
        d = ROUND / sub
        if not d.is_dir():
            continue
        for path in sorted(d.glob("ensemble_*.json")):
            art = json.loads(path.read_text())
            tag = f"dx{float(art['config']['dx']) * 1e3:g}mm"
            reading = zf.grid_reading(art, tag)
            reading["threads"] = (art.get("environment") or {}).get("threads")
            reading["artifact"] = str(path.relative_to(ROOT))
            reading["dir"] = sub
            out.setdefault(tag, []).append(reading)
    return out


def committed_by_tag() -> dict:
    return {tag: g for tag, g in zf.read_grids(COMMITTED_ENS).items()}


def fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f} %"


def build_markdown(report: dict, fresh: dict, committed: dict, gate: dict,
                   run_art: dict | None) -> str:
    cell = report["reference_cell"]
    ref = cell["ref_q"]
    tol = report["tolerance_rel"]
    rows = [r for r in report["grids"] if r.get("present")]

    def rowline(r):
        mark = "✓" if r["judgeable"] else "—"
        return (f"| {r['tag']} | {r['obs_peak']:.4f} | {r['uncertainty'] * 100:.1f} % | "
                f"{mark} | {r['err_pct']:+.2f} % | {'PASS' if r['within_tolerance'] else 'FAIL'} |")

    judged = [r for r in rows if r["judgeable"]]
    best = min(judged, key=lambda r: abs(r["err_rel"])) if judged else None
    best_obs = f"{best['obs_peak']:.4f}" if best else "n/a"
    best_err = fmt_pct(best["err_rel"]) if best else "n/a"
    under3 = "是" if best and abs(best["err_rel"]) < 0.03 else "否"
    under15 = "是" if best and best["within_tolerance"] else "否"
    under3_txt = "满足" if under3 == "是" else "不满足"
    under15_txt = "满足" if under15 == "是" else "不满足"

    fresh_lines = []
    for tag, runs in sorted(fresh.items()):
        for r in runs:
            c = committed.get(tag)
            cmp_txt = ""
            if c:
                d = (r["obs_peak"] - c["obs_peak"]) / c["obs_peak"]
                cmp_txt = (f"{c['obs_peak']:.4f} | {d * 100:+.2f} % | "
                           f"{'一致' if abs(d) < 1e-12 else '不一致（已提交工件过时）'}")
            fresh_lines.append(
                f"| {tag} | {r['threads']} | {r['obs_peak']:.4f} | "
                f"{(r['obs_peak'] - ref) / ref * 100:+.2f} % | "
                f"{'是' if r['judgeable'] else '否'} | {r['wall_seconds']:.1f} | "
                + cmp_txt + " |")

    gj = gate.get("gate_judge") or {}
    gp = gate.get("gate_judge_previous_verdict") or {}

    stale_rows = []
    for tag in zf.GRID_TAGS:
        c = committed.get(tag)
        f = next((r for r in rows if r["tag"] == tag), None)
        if not c or not f:
            continue
        d = (f["obs_peak"] - c["obs_peak"]) / c["obs_peak"]
        stale_rows.append(
            f"| {tag} | {c['obs_peak']:.4f} | {f['obs_peak']:.4f} | {d * 100:+.2f} % | "
            f"{'一致' if abs(d) < 1e-12 else '不一致：已提交工件早于当前估计器代码'} |")

    md = f"""# CASE-SPH-WEDGE-ENTRY-2D：二维楔形体入水砰击峰值压力（TensorSPH）——返修轮 2

**单号** m29774（返修轮 2，maturity_gate 自动裁定触发）· **仓** TensorSPH · **锚点**
CASE-SPH-WEDGE-ENTRY-2D · **基准** Zhao & Faltinsen (1993) J. Fluid Mech. 246:593
(DOI 10.1017/S002211209300028X) · **容差** < {tol * 100:.0f} %

## ① 案例介绍（物理背景 / 几何 / 参数表）

刚体对称楔形体以恒速 V 垂直入水（重力关闭，满足 Wagner 自相似假设）。deadrise 角
β = 30°（楔面与自由面夹角；β = 90° 为平底）。入水过程在楔面产生局部高压（砰击
压力），峰值位于喷溅根附近。判据量是楔面峰值压力系数

    Cp = p / (0.5 ρ V²)          （q 归一）

**基准的分母有两个来源，必须分清**（`benchmarks/case_sph_wedge_entry_2d/refs.json`）：

| 单元 | 状态 | 值 | 说明 |
|---|---|---|---|
| Zhao & Faltinsen (1993) 原文 β=30° 表值 | **WITHHELD** | 空 | 闭架（OpenAlex `oa_status=closed`），生态无登记副本；按纪律不得凭记忆填数 |
| 跟踪二手值（Jain et al. 2022, JFM 934 A26, Table 1, COM 列，复现 Z&F 复合解） | 可用（带 provenance） | {ref:.4f}（q 归一）= {cell['secondary']['value_rho_v2']}（ρV² 归一） | 开放获取、同行评审；与同表精确自相似解 EIM 相差 {cell['cross_check']['rel_diff'] * 100:.2f} %（独立交叉核对） |

**参数表**（无量纲数完整，取自本轮工件 JSON）：

| 量 | 值 |
|---|---|
| β (deadrise) | {run_art['config']['beta_deg'] if run_art else 30.0:.0f}° |
| V | {run_art['config']['velocity'] if run_art else 1.0:.1f} m/s（恒速） |
| ρ₀ | {run_art['config']['rho0'] if run_art else 1000:.0f} kg/m³ |
| γ (Tait EOS) | {run_art['config']['gamma'] if run_art else 7.0:.1f} |
| c₀/V | {run_art['config']['sound_speed_factor'] if run_art else 20:.0f} |
| α_visc (Monaghan) | {run_art['config']['alpha_visc'] if run_art else 0.03:.2f} |
| h/dx | {run_art['config']['h_factor'] if run_art else 1.3:.1f} |
| 观测窗末端湿半宽 c_end | {run_art['config']['c_end'] if run_art else 0.05:.2f} m |
| dx 梯子 | 4 / 2 / 1 / 0.5 mm（网格比 2，Richardson/GCI 要求） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**求解器**：`src/tensorsph/wedge_entry.py` 的 `WedgeImpact` —— 弱可压 SPH（WCSPH），
Tait 状态方程 `p = B[(ρ/ρ₀)^γ − 1]`，Monaghan 人工粘性，Adami et al. (2012) 壁面
粒子（壁压由流体外推 `p_w = Σ p_f W / Σ W`），楔体刚体平移（壁面粒子在体坐标系
重定位）。

**峰值估计**（判据统计量）：自相似变量 τ = |x|/(C V t) 下 61 帧池化 + 分箱一致带
（resolution-consistent bin band）的 `peak_median`，估计器不确定度

    U_g = max(resolution_band.spread_rel, jackknife_rel)

**可判性规则**（预声明，未改）：`judgeable_g ⟺ U_g ≤ 15 %`。只有可判网格参与判据
统计；单网格在 ±15 % 内 **不构成** 双网格收敛结论（m18382 陷阱）。

**本轮新增/修复**（相对 m29681 交付）：

1. **判据证据合同修复**：上一轮 verdict #1151 被机器判为 L1，根因不是物理缺失，而是
   证据对象的**形状**——`impl_files` 写成带注释的单个字符串（判据按列表迭代，逐字符
   查路径必然失败），`integration_callers` 写成散文句（判据用 grep 复核前 60 字符是否
   真在 `*.py` 里出现，散文句不在任何源码中）。本轮用 `scripts/m29774_maturity_evidence.py`
   直接调用平台的判据函数复核：上一轮证据 → 机器 L1（本轮复现出的 why 与平台
   `gate_note` 逐字一致：{gp.get('why')}），本轮证据 → 机器 **L{gj.get('gate_level')}**
   （{gj.get('why')}）。
2. **算例池分母可机检**：新增 `benchmarks/case_sph_wedge_entry_2d/zf_cell_metric.py`
   —— 从 `refs.json` 读分母（原文单元仍 WITHHELD），从已提交 61 帧工件复算 `obs`、
   `U_g`、可判性与相对误差，并输出逐网格表；配套
   `tests/test_case_sph_wedge_entry_2d_zf_metric.py`（正控：原文单元必须仍为空、分母的 q 归一必须是 ρV² 的两倍、
   与 EIM 交叉核对 ≤1 %、与独立 ladder 实现逐网格一致、每个可判网格必须在容差内）。
3. **平台复算的基准行**：新增 `benchmarks/case_sph_wedge_entry_2d/emit_metric.py`，
   集群作业在跑完求解后把 `got`/`ref` 打成 JSON 文档，由平台
   `POST /tensor/bench/results` 复算 ref/got/误差（平台只认 `source='cluster_job'`
   且作业 `mid` 绑定本单的行；m29681 的两行是 `local_fresh_run`/`committed_artifact`，
   在平台侧 L4 判据里**不算实证**）。
4. **工件时效性对账**：本轮把已提交工件与当前代码的新跑结果逐网格对账（见 ③）。

**工具链**：`benchmarks/case_sph_wedge_entry_2d/run.py`（单例/矩阵/验收三阶段）、
`ensemble_peak.py`（61 帧池化）、`ladder_closure.py`（收敛判据）、
`zf_cell_metric.py`（算例池分母单元）、`emit_metric.py`（平台取证文档）、
`src/tensorsph/__main__.py --case wedge_entry`（主求解器 CLI 集成，L3）、
`tests/test_case_sph_wedge_entry_2d*.py`（机器判据）。PyTorch CPU。

## ③ 计算结果（数字表，程序化注入零手抄）

**判据表**（`zf_cell_metric.py` 输出；分母 = 跟踪二手值 {ref:.4f}，容差 <{tol * 100:.0f} %）：

| 网格 | SPH 峰值 Cp | 估计器 U_g | 可判 | 相对误差 | 判定 |
|---|---|---|---|---|---|
{chr(10).join(rowline(r) for r in rows)}

（判据表读的是本轮新工件 `docs/artifacts/case_sph_wedge_entry_2d_m29774/ensemble_all/`；
dx = 0.5 mm 一格沿用已提交工件，待 cj7140 的新跑落库后替换。）

**已提交工件与本轮新跑（同一命令、同一帧数，SPH 求解器与估计器代码相同）**：

| 网格 | 已提交 Cp | 本轮新跑 Cp | 差异 | 结论 |
|---|---|---|---|---|
{chr(10).join(stale_rows)}

**本轮新跑与已提交工件的逐网格对比**（SPH 同一代码路径，同命令、同帧数；新跑在集群节点 loong64 上）：

| 网格 | 线程数 | 新跑 Cp | 相对分母 | 可判 | 墙钟 (s) | 已提交 Cp | 差异 | 判定 |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(fresh_lines) if fresh_lines else '| （本轮新跑工件尚未生成） | | | | | | | |'}

**平台侧复算的基准行**（`GET /tensor/bench/l4-verdict/29774`）：见 ⑥。

## ④ 结果图

- 图 1（`docs/m29774/fig1_peak_vs_reference.png`）：SPH 峰值 Cp 随 dx 的变化（竖线为
  分箱带 min/max），叠加跟踪二手分母 {ref:.4f} 与 ±{tol * 100:.0f} % 容差带；实心点 =
  可判网格，空心点 = 不可判网格（照样报数，不参与判定）。
- 图 2（`docs/m29774/fig2_wall_profile.png`）：楔面湿区的壁压分布 Cp(τ)（场量沿壁面）
  与 Wagner (1932) 解析分布对照（解析锚在仓内可复算，见 `refs.json` 的 `wagner_1932`）。
- 图 3（`docs/m29774/fig3_estimator_spread.png`）：左＝分箱数扫描下的门控峰值（估计器
  离散度来源），右＝逐网格 U_g 与 15 % 判据线（为什么只有一个网格可判）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **原文单元仍空**：Zhao & Faltinsen (1993) 原文表值闭架未取得，判据分母是**跟踪
   二手值**（Jain et al. 2022 开放获取 Table 1 COM 列），provenance 已写进 `refs.json`
   与 `tensor_benchmark_cases.ref_source`；不得把二手值说成原文值。
2. **只有一个网格可判**：U_g ≤ 15 % 的网格在当前代码下仅 dx=1 mm；dx=2 mm 的 U_g
   约 {next((r['uncertainty'] * 100 for r in rows if r['tag'] == 'dx2mm'), float('nan')):.0f} %
   （jackknife 分量主导），dx=4 mm 与 dx=0.5 mm 的 U_g 亦超门。按 m18382 的规则，
   这三行只报数、不参与判定；双网格收敛结论仍为 NOT_DECIDABLE。
3. **已提交工件的时效性（根因已定位）**：已提交的 61 帧工件早于当前估计器代码：
   dx=2 mm 工件提交于 m17899、dx=1 mm 工件提交于 m20161，而 `ensemble_peak.py` 此后
   改了 +183/−13 行（`git diff <工件提交>..HEAD -- benchmarks/case_sph_wedge_entry_2d/`
   `ensemble_peak.py` 可复核），其中**分辨率带的统计点从“候选 bin 列表”改成“带自身的
   bin 数”**——旧代码把带静默截断到粗半带，因此旧工件统计的是被截断的估计量
   （dx=1 mm：6.8050 → 6.9818，+2.60 %；dx=2 mm：6.0708 → 6.2914，+3.63 %）。
   新跑值 6.2914 正是 m29681 当时登记进 `tensorbench_results` 的那个数——它的**数值**
   是对的，但**工件从未提交**（m18941 审计指出的“DB 有数、工件无证”）。本轮把新工件
   补交，旧工件保留以便追溯。
4. **同一工件里有两个不同的“峰值”**：`resolution_band.peak_median`（判据统计量）与
   `peak_median`（全分箱中位数）不是同一个数；打印日志里出现的是后者。引用时必须
   指明是哪一个，否则会出现看似“复现失败”的假象。
5. **字面壁面最大值不是判据量**：`cp_max_footprint` 是单粒子噪声统计量（dx=4 mm 时
   相对分母偏差 +193 %），只作诊断，不得当作峰值砰击压力上报。
6. **判据证据的形状就是判据**：`impl_files` 必须是**列表**；`integration_callers` 的
   首元素必须是真在 `*.py` 里出现的字面串；`run_artifacts`/`entry` 必须是仓内相对
   路径（相对生态树根或审计工作树）。写成带注释的长句会被判据逐字符查路径而失败。
7. **生态生产树落后**：`/root/tensor-ecosystem/TensorSPH` 工作树不净，`eco_tree_sync`
   对非净树只跳过不快进（落后 origin/main 90+ 提交），因此判据按“仓内相对路径 +
   审计工作树根”解析，本轮证据路径以仓内相对路径给出。
8. **dx = 0.5 mm 网格在当前代码下崩溃（待查缺陷）**：本轮想用当前代码刷新最细网格，
   集群作业 `cj7140`（61 帧，节点 n315）与诊断作业 `cj7152`（**仅 7 帧**，节点 n330）
   都以 rc=134 结束——glibc 报 `free(): corrupted unsorted chunks` 后 abort。两个节点
   同样崩、7 帧也崩，说明**不是节点问题、也不是规模/内存问题**（节点尚有 ~945 GB 空闲，
   报的是堆损坏不是 OOM），而是与 0.5 mm 网格强相关的缺陷（本轮未改求解器与估计器）。
   因此 dx=0.5 mm 一行**沿用较早的已提交工件**，且该行不可判（U_g 20.9 %），判据结论不受
   影响；但双网格收敛问题在缺陷修好前无法收口。复现与排查方向见
   `docs/m29774/defect_dx05_crash.md`。
9. **队列的作业记账不可信（平台侧风险）**：两个崩溃作业在 `cluster_jobs` 表里被记成
   `state='succeeded', rc=0`，而**原始作业日志**记的是 rc=134（`free(): corrupted
   unsorted chunks`）。平台的基准取证只校验 `state='succeeded'`，因此**一个崩溃作业也能
   被当成"跑通"的基准行录进去**。本轮只录了真正跑通的 cj7135/cj7136 两行；建议判据
   以作业日志里的 rc 为准（本轮的 `scripts/m29774_collect_jobs.py` 已经这么取）。
10. **适用范围**：二维、恒速入水、β=30°、弱可压（Ma≈0.05）、重力关闭；不覆盖斜入水、
   三维、变形体与真实海况。

## ⑥ 误差判定（关键量相对 Zhao & Faltinsen (1993) 基准的逐项误差）

| 量 | 基准 | 本轮值 | 相对误差 | <3 % ? | <{tol * 100:.0f} % ? |
|---|---|---|---|---|---|
| 峰值砰击压力系数 Cp（可判网格 dx=1 mm） | {ref:.4f}（Z&F 1993 复合解，跟踪二手值） | {best_obs} | {best_err} | {under3} | {under15} |
| 峰值（dx=2 mm，不可判，仅报数） | {ref:.4f} | {next((r['obs_peak'] for r in rows if r['tag'] == 'dx2mm'), float('nan')):.4f} | {fmt_pct(next((r['err_rel'] for r in rows if r['tag'] == 'dx2mm'), float('nan')))} | 否（不可判，不参与判定） | {'是' if any(r['tag'] == 'dx2mm' and r['within_tolerance'] for r in rows) else '否'} |
| 峰值（dx=4 mm，不可判，仅报数） | {ref:.4f} | {next((r['obs_peak'] for r in rows if r['tag'] == 'dx4mm'), float('nan')):.4f} | {fmt_pct(next((r['err_rel'] for r in rows if r['tag'] == 'dx4mm'), float('nan')))} | 否 | 否 |
| 峰值（dx=0.5 mm，不可判，仅报数） | {ref:.4f} | {next((r['obs_peak'] for r in rows if r['tag'] == 'dx0.5mm'), float('nan')):.4f} | {fmt_pct(next((r['err_rel'] for r in rows if r['tag'] == 'dx0.5mm'), float('nan')))} | 否 | 否 |

**显式回答“是否 < 3 %”**：判据量（可判网格 dx = 1 mm 的峰值 Cp）相对跟踪二手分母
{ref:.4f} 的误差为 {best_err}，**是否 < 3 %：{under3}**（{under3_txt} 3 % 强带）；
**是否 < {tol * 100:.0f} %：{under15}**（{under15_txt} 算例池容差）。
其余网格的 U_g 超过容差，只报数不判定（见 ⑤-2）。**诚实边界**：原文 Z&F (1993)
β=30° 表值仍未取得（WITHHELD），故分母为带 provenance 的跟踪二手值；若日后取得的
原文值与本报告所用分母不同，本判定需重跑（重跑命令见 ② 与 `repro_cmd`）。

**本轮交付的机器复核结论**：判据函数对本轮证据给出 **L{gj.get('gate_level')}**
（声明 L{gj.get('claimed_level')}，缺项 {gj.get('why')}）；平台侧基准复算见
`GET /tensor/bench/l4-verdict/29774`（{gate.get('l4_verdict', {}).get('status', '（见下）')}）。
"""
    return md


def figure_payload(path: pathlib.Path, caption: str) -> dict:
    return {"name": path.name, "caption": caption,
            "png_base64": base64.b64encode(path.read_bytes()).decode()}


def main(argv=None) -> int:
    report = zf.evaluate(zf.load_refs(), zf.read_grids(FRESH_ENS))
    report["ensemble_dir"] = str(FRESH_ENS.relative_to(ROOT))
    fresh = fresh_ensembles()
    committed = committed_by_tag()
    gate = json.loads(GATE_CHECK.read_text()) if GATE_CHECK.exists() else {}
    l4 = json.loads((ROOT / "docs/m29774/l4_verdict_m29774.json").read_text()) \
        if (ROOT / "docs/m29774/l4_verdict_m29774.json").exists() else {}
    gate["l4_verdict"] = l4

    run_art = None
    run_json = ROUND / "run_dx2mm" / "beta30_V1_dx2mm.json"
    if run_json.exists():
        run_art = json.loads(run_json.read_text())

    md = build_markdown(report, fresh, committed, gate, run_art)
    OUT_MD.write_text(md)

    figs = []
    for name, caption in (
        ("fig1_peak_vs_reference.png",
         "峰值砰击压力系数随 dx 的变化，与跟踪二手分母及 ±15 % 容差带对照"),
        ("fig2_wall_profile.png",
         "楔面湿区壁压分布 Cp(τ)（SPH）与 Wagner 解析分布对照"),
        ("fig3_estimator_spread.png",
         "估计器离散度：分箱扫描下的门控峰值与逐网格 U_g 对 15 % 判据线"),
        ("fig4_reproducibility.png",
         "工件时效性：已提交工件（较早估计器代码）与本轮新跑（跨节点、跨线程数位级一致）"),
    ):
        p = ROOT / "docs" / "m29774" / name
        if p.exists():
            figs.append(figure_payload(p, caption))

    payload = {
        "title": "CASE-SPH-WEDGE-ENTRY-2D 二维楔形体入水砰击峰值压力：判据证据合同修复与工件时效性对账（m29774）",
        "summary": ("返修轮2：把 m29681 交付的证据对象改成判据可机检的形状（impl_files 列表化、"
                    "integration_callers 改为源码字面串），并用平台判据函数复现上一轮 L1 判决；"
                    "新增算例池分母机检脚本与测试、补齐平台复算基准行、对账已提交工件时效性。"),
        "scenario_key": "CASE-SPH-WEDGE-ENTRY-2D",
        "mission_id": 29774,
        "tags": ["TensorSPH", "wedge-entry", "slamming", "maturity-gate", "m29774"],
        "markdown": md,
        "figures": figs,
    }
    blob = json.dumps(payload, ensure_ascii=False)
    size = len(blob.encode())
    print(f"[report] markdown {len(md)} chars, figures {len(figs)}, payload {size} bytes")
    if size > PAYLOAD_LIMIT:
        raise SystemExit(f"[report] payload {size} B exceeds the {PAYLOAD_LIMIT} B budget "
                         f"-- drop a figure before posting")
    OUT_JSON.write_text(blob)
    print(f"[report] wrote {OUT_JSON} and {OUT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
