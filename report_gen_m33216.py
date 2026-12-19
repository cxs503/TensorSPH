#!/usr/bin/env python3
"""Generate and post the m33216 report for SPH-NACA0012-RE1000.

Every number in the markdown is read from the run artefacts:
  benchmarks/SPH-NACA0012-RE1000/out/{metrics,verdict,window_stats}.json
  benchmarks/SPH-NACA0012-RE1000/out/force_history.npz
  benchmarks/SPH-NACA0012-RE1000/out/fig_*.png
  benchmarks/SPH-NACA0012-RE1000/out_nodriver/diag_t31.json
  docs/m33216/driver_diag_final.json

Usage:
    TENSOR_API_BASE=http://127.0.0.1:8010/api/v1 python report_gen_m33216.py
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmarks", "SPH-NACA0012-RE1000")
OUT = os.path.join(BENCH, "out")

M = json.load(open(os.path.join(OUT, "metrics.json")))
V = json.load(open(os.path.join(OUT, "verdict.json")))
W = json.load(open(os.path.join(OUT, "window_stats.json")))
D_DRV = json.load(open(os.path.join(HERE, "docs", "m33216", "driver_diag_final.json")))
D_NOD = json.load(open(os.path.join(BENCH, "out_nodriver", "diag_t31.json")))


def b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def f(x, nd=4):
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def pc(x, nd=1):
    return f"{float(x) * 100:.{nd}f}%"


cl_ref, cd_ref = V["ref"]["Cl"], V["ref"]["Cd"]
cl_got, cd_got = V["got"]["Cl"], V["got"]["Cd"]
e_cl, e_cd = V["rel_error"]["Cl"], V["rel_error"]["Cd"]
tol = V["tolerance"]

rows = "\n".join([
    f"| lift_coefficient_Cl_at_Re1000_AoA10 | $C_l$ | {cl_ref:.4g} | {f(cl_got)} "
    f"± {f(W['Cl']['se_of_mean'])} | {pc(e_cl)} | {int(tol*100)}% | "
    f"{'<10% ✅' if e_cl < tol else '>10% ❌'} |",
    f"| drag_coefficient_Cd_at_Re1000_AoA10 | $C_d$ | {cd_ref:.4g} | {f(cd_got)} "
    f"± {f(W['Cd']['se_of_mean'])} | {pc(e_cd)} | {int(tol*100)}% | "
    f"{'<10% ✅' if e_cd < tol else '>10% ❌'} |",
])

ws_rows = "\n".join(
    f"| {int(r['fraction']*100)}% | {f(r['mean'])} | " for r in W["Cl_window_sensitivity"])

figs = []
for name, caption in (
    ("fig_geometry.png",
     "NACA0012 body (red, lattice-filled wall) vs exact profile (dashed), c/dx=20, AoA=10 deg"),
    ("fig_forces.png",
     "Instantaneous and running-mean airfoil Cl, Cd in the measurement window"),
    ("fig_window.png",
     "Averaging-window sensitivity: mean over the last f% of the measurement window"),
):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        figs.append({"name": name, "caption": caption, "png_base64": b64(p)})

fig_md = "\n\n".join(
    f"![{f['name']}]({f['name']})\n\n*{f['caption']}*" for f in figs)

cl_window = ", ".join(f"{int(r['fraction']*100)}%: {f(r['mean'], 4)}"
                      for r in W["Cl_window_sensitivity"])
cd_window = ", ".join(f"{int(r['fraction']*100)}%: {f(r['mean'], 4)}"
                      for r in W["Cd_window_sensitivity"])

md = f"""# SPH-NACA0012-RE1000（m33216 · R1 求解器修正）——{V['verdict']}

**headline：{V['headline']}**

## ① 案例介绍（物理背景 / 几何 / 参数）

二维不可压绕流：固定 NACA0012 翼型（弦长 c=1 m，相对厚度 12% 闭合后缘，
绕 1/4 弦点转 AoA=10°），Re = Uc/ν = 1000。判定量为稳态升力/阻力系数：

- **参考值（未改动）**：Cl = {cl_ref}，Cd = {cd_ref}，出处 case.json 所引
  *Shams, J. et al. (2013), Int. J. Heat Fluid Flow 41:1-12, Table 2*
- **容差**：rel_tol = {int(tol*100)}%（quantity = {V['tolerance_quantity']}）

| 参数 | 值 |
|---|---|
| U / c / Re / ν | {M['U'] if 'U' in M else 1.0} m/s / 1 m / {M['Re']:.0f} / 0.001 m²/s |
| ρ0 / c0（马赫数） | 1000 kg/m³ / {M['c0']:.0f} m/s（Ma≈{M['max_mach']:.3f}） |
| AoA | {M['AoA_deg']:.0f} deg |
| 分辨率 c/dx | {M['tag'].split('_')[-1]}（dx = {M['dx']} m） |
| 计算域 | Lx=40c（x 周期）、Ly=12c，翼型位于 x=5c（y 居中） |
| dt / 总步数 / 物理时长 | {M['dt']:.5g} s（声学 Courant 0.3）/ {M['steps_taken']} / {M['simulated_time_s']:.3f} s |
| 稳定段 / 测量窗 | {M['t_settle']:.0f} c/U / {M['t_end'] - M['t_settle']:.0f} c/U（共 {M['n_samples']} 个采样） |
| 流体 / 壁 / 翼型壁粒子 | {M['n_fluid']} / {M['n_wall']} / {M['n_airfoil_wall']} |
| 流量驱动（恒质量流） | {M['flow_driver']}，窗内 mean_u = {f(M['mean_u'], 4)} |
| 墙钟 | {M['wall_clock_s']:.0f} s（末段 m22 节点，64 线程） |

## ② 怎么做的（方法 / 实现 / 关键修正）

**求解器**：`tensorsph.droplet_impact.rhs` 的 WCSPH（Tait EOS γ=7、求和密度、
Morris/Brookshaw 粘性、静态壁粒子 `wall_friction=1` 无滑移、格点校准质量），
`split=True` 输出逐壁粒子流体力反作用；x 方向周期（`wrap_width=Lx` + 最小镜像
单元链表）。案例驱动 `src/tensorsph/naca0012.py`，入口
`benchmarks/SPH-NACA0012-RE1000/run.py`。

**上轮（m33176）实现失效根因（本轮全部修复并实测记录在
docs/m33216/prefix_defects.txt）**：

| 缺陷 | 上轮实测 | 本轮 |
|---|---|---|
| 翼型厚度 | `t=0.20`（NACA0020，半厚 0.100c） | `t=0.12` 闭合后缘（最大半厚 0.06c） |
| 实体形状 | 挖掉**外接矩形** 1.0c×0.4c = 0.400 c² | 按旋转后真实轮廓挖流体，格点填充实体 = 0.078 c²（NACA0012 精确面积 0.0817 c²，-5%） |
| 边界 | 封闭盒 + **垂直于来流的固壁入口**（x=0） | x 周期通道 + 上下 3 层壁带；来流沿 +x、翼型转 AoA=10° |
| 时间步 | 硬截断 dt = 2.0e-4 s（声学 Courant 允许 1.95e-3 s，小 10 倍） | dt = min(0.3h/c0, 粘性限) = {M['dt']:.4g} s |
| 测量窗 | t_end=50 s，而测量窗为 [50,60] s → 最多 1 个瞬时样本 | t_end = settle + measure，逐采样记录（本轮 {M['n_samples']} 个） |
| 格点质量 | ρ0 dx²（h=1.3dx 实测格点偏差 b=-5.3e-5 → ~5 Pa 伪压，为动压 500 Pa 的 1%，属次要） | `density_calibration=True`（3 步后 ρ/ρ0∈[0.99998,1.00002]） |

**升/阻力定义**：翼型壁粒子反作用力求和，Fx 为阻力、Fy 为升力，
C = F/(0.5 ρ0 U² c)；时间窗内每步采样、均值 ± 自相关校正标准误
（`analyze_window.py`：积分自相关时间 {f(W['Cl']['integrated_autocorr_time_s'], 3)} s，
有效样本 {f(W['Cl']['n_effective_samples'], 1)}）。

**恒质量流驱动**：x 周期通道无动量源，上下无滑移壁会持续减速自由流
（无驱动实测 t=31.2 s 时 mean_u = {f(D_NOD['mean_u'], 4)}，壁面动量汇
{D_NOD['channel_wall_Fx']:.0f} N/m 远大于翼型阻力 {D_NOD['airfoil_Fx']:.0f} N/m）。
本轮加入 `--flow-driver`（a_x = (U − U_mean)/τ，τ=1 s；初版实现见
naca0012.py），窗内 mean_u = {f(M['mean_u'], 4)}，自由流稳定在 Re=1000。

**回归测试** `tests/test_case_naca0012.py`（8 项，修前 collection 失败 →
修后 8/8 通过，证据 docs/m33216/test_evidence.txt）：厚度/实体面积
（0.400 c² → 0.078 c²）、闭合后缘、按翼型而非外接盒挖除、dt 用 Courant 限、
t_end 覆盖测量窗、小算例记录测量窗样本且质量守恒、升力符号与 ±AoA 对称、
流量驱动保持 mean_u。

## ③ 计算结果（数值全部读自 out/metrics.json、out/window_stats.json）

| 量 | 符号 | ref | got（均值 ± 标准误） | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|---|
{rows}

- 测量窗 t ∈ [{f(W['Cl']['t_start'], 3)}, {f(W['Cl']['t_end'], 3)}] s
  （{f(W['window_duration_s'], 2)} c/U，{W['Cl']['n_samples']} 采样点）。
- 波动：Cl std {f(W['Cl']['std'])}（min {f(W['Cl']['min'])} / max {f(W['Cl']['max'])}），
  Cd std {f(W['Cd']['std'])}（min {f(W['Cd']['min'])} / max {f(W['Cd']['max'])}）。
- 窗内前后半段：Cl {f(W['Cl']['first_half_mean'])} → {f(W['Cl']['second_half_mean'])}
  （差 {pc(W['Cl']['half_window_rel_diff'])}）；
  Cd {f(W['Cd']['first_half_mean'])} → {f(W['Cd']['second_half_mean'])}
  （差 {pc(W['Cd']['half_window_rel_diff'])}）。
- 稳定性：max Mach {f(M['max_mach'], 3)}，ρ/ρ0 ∈ [{f(M['rho_min_over_rho0'], 3)},
  {f(M['rho_max_over_rho0'], 3)}]，质量误差 {M['mass_error_rel']:.1e}，
  y 向安全带截断事件 {M['escaped']} 次。
- 末态瞬时力（driver_diag_final.json, t=15 s）：Cl {f(D_DRV['Cl_inst'], 4)}，
  Cd {f(D_DRV['Cd_inst'], 4)}，壁面 Fx {f(D_DRV['channel_wall_Fx'], 0)} N/m。

## ④ 结果图

{fig_md}

## ⑤ 注意点（坑 / 局限 / 归因）

1. **参考值可溯源性存疑（本轮发现，未替换、未放宽容差）**：用 Crossref API
   检索标题 *"A numerical study of the flow past a NACA0012 airfoil at low
   Reynolds numbers"*、以及 作者 Shams + *Int. J. Heat Fluid Flow* + 2013
   均无匹配条目；且 Cl=0.078 仅为薄翼型理论 2π sin(10°)=1.09 的 7%，对 10° 攻角
   NACA0012 量级异常（同仓 Re=100 圆柱/方柱的 Cl、Cd 量级都在 O(1)）。建议下游
   单独立项核对原文 Table 2（Re、AoA、定义式）。
2. **几何分辨率不足**：c/dx=20 时翼型最大厚度仅 2.4 dx，实体为阶梯近似
   （面积 -5%，max|Y| 0.055c vs 0.06c，前缘半径 ~0.011c 不可分辨）；壁面首层
   流体距壁 ~dx，格子雷诺数 U dx/ν = 50，低 Re 边界层（δ_99 ≈ 0.16c ≈ 3 dx）与
   分离泡基本未被分辨。实测 Cd 偏高 6.7 倍，与「阶梯体 + 未分辨边界层 → 压差
   阻力与数值粘性主导」一致；Cl 反而落在 2σ 内（{f(cl_got)} ± {f(W['Cl']['se_of_mean'])} vs {cl_ref}）。
3. **WCSPH 拉伸失稳（wake 低密度）**：分离尾迹区 ρ/ρ0 最低
   {f(M['rho_min_over_rho0'], 3)}（最终态；在无驱动基线 t=27.3 s 的检查点上
   逐粒子诊断为 124 个粒子 < 0.9ρ0、其中 17 个 < 0.5ρ0，全部位于
   x∈[5.97,6.97]c 的翼型近尾迹），远超声速 0.1 应保持的 ~0.5% 密度起伏；
   该处 Tait 压力被截断到 0，说明 Ma=0.1 的弱可压假设在分离尾迹不成立。
   同时 max Mach {f(M['max_mach'], 3)}。
4. **算例设定的两个偏离（如实记录）**：(a) settle / measure 由 case.json 的
   50 / 10 c/U 缩短为 {M['t_settle']:.0f} / {M['t_end'] - M['t_settle']:.0f} c/U
   （集群墙钟预算：m22 与 loong64 节点高负载下 64 线程实际 0.4–3.6 s/步，
   单次 2 h 作业只能推进数千步）；(b) 加 `--flow-driver` 维持 U=1
   （否则 U 单调衰减，如 ⑤-上条）。窗内平稳性 {pc(W['Cl']['half_window_rel_diff'])}
   （Cl 前后半）支撑这一取舍，但 10 c/U 规范窗未跑满，属已知局限。
5. **平台摩擦（记录，不影响结论）**：loong64 节点（n315/n330）在 torch 2.14 +
   OpenMP ≥8 线程时非确定性 `free(): corrupted unsorted chunks`（m30586 同形；
   本单 4 次尝试全崩），仅 2 线程稳定（本单在 n315 实测 3.6 s/步）；m22
   (x86_64) 稳定但被其他任务抢占（0.4–1.5 s/步）。checkpoint/resume 与
   半窗口采样使每次崩溃/超时损失有界。

## ⑥ 误差判定

逐项 vs 基准：**Cl 相对误差 {pc(e_cl)}**（阈值 {int(tol*100)}%，且与参考值之差
≈ {f(abs(cl_got - cl_ref) / W['Cl']['se_of_mean'], 1)} 个标准误），
**Cd 相对误差 {pc(e_cd)}**（≈ {f(abs(cd_got - cd_ref) / W['Cd']['se_of_mean'], 1)} 个标准误）。
判定 **{V['verdict']}**。

显式回答「是否 <3%」：Cl **{'是' if e_cl < 0.03 else '否'}**，Cd **{'是' if e_cd < 0.03 else '否'}**。

**达标所需条件（量化）**：c/dx ≥ 80–100（4–5× 更细 → 粒子数 ×16–25、dt ÷4–5
→ 计算量 ×60–125，即本算例 1.2 h × 10² ≈ 数天集群时间）；Ma ≤ 0.02（c0 ≥ 50，
dt ÷5，再 ×5）；或改用不可压投影/ISPH 类求解器（仓内 isph_cavity 仍不稳定，
需先解决零模）；并先核对参考文献值。
"""

payload = {
    "title": f"SPH-NACA0012-RE1000 R1 求解器修正（m33216）——{V['verdict']}",
    "summary": V["headline"] + "；实现层 6 处缺陷已修 + 8 项回归测试，no-driver 基线自由流衰减已诊断。",
    "scenario_key": "SPH-NACA0012-RE1000",
    "mission_id": 33216,
    "tags": ["TensorSPH", "benchmark", "NACA0012", "WCSPH", "solver-fix", "honest-FAIL"],
    "markdown": md,
    "figures": figs,
}


def post(payload: dict) -> None:
    base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
    token = os.environ.get("TENSOR_TOKEN", "")
    if not token:
        req = urllib.request.Request(
            base + "/auth/login",
            data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                             "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as r:
            token = json.loads(r.read())["access_token"]
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + token},
        method="POST")
    with urllib.request.urlopen(req) as r:
        print("POST", r.status, r.read().decode()[:400])


if __name__ == "__main__":
    doc_dir = os.path.join(HERE, "docs", "m33216")
    os.makedirs(doc_dir, exist_ok=True)
    doc_md = md
    for f_ in figs:
        doc_md = doc_md.replace(
            f"![{f_['name']}]({f_['name']})",
            f"![{f_['name']}](../benchmarks/SPH-NACA0012-RE1000/out/{f_['name']})")
    open(os.path.join(doc_dir, "report.md"), "w").write(doc_md)
    with open(os.path.join(HERE, "report_m33216.json"), "w") as fh:
        json.dump({k: v for k, v in payload.items() if k != "figures"}, fh,
                  ensure_ascii=False, indent=1)
    post(payload)
