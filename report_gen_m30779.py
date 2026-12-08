#!/usr/bin/env python3
"""Generate and post the m30779 R1 report (all numbers injected from JSON)."""
import base64
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmarks", "SPH-BURGERS-1D-VISCOUS")

res = json.load(open(os.path.join(BENCH, "results.json")))
ver = json.load(open(os.path.join(BENCH, "verdict.json")))
case = json.load(open(os.path.join(BENCH, "case.json")))

run = res["run"]
cmp_ = res["comparison"]
ref, got, rel = cmp_["ref"], cmp_["got"], cmp_["rel_error"]
per_q = cmp_["per_quantity_within_tol"]
l2_rel = cmp_["l2_rel_error_0_to_0.1"]
cfg = res["config"]

png_b64 = open(os.path.join(BENCH, "profile_comparison.png.base64")).read() \
    if os.path.exists(os.path.join(BENCH, "profile_comparison.png.base64")) \
    else base64.b64encode(open(os.path.join(BENCH, "profile_comparison.png"), "rb").read()).decode()

QNAMES = {
    "u_at_shock_centre_x_0": "u(x=0) 冲击中心速度",
    "u_at_x_0.01": "u(x=0.01)",
    "u_at_x_0.02": "u(x=0.02)",
    "u_at_x_0.05": "u(x=0.05) 远场极限",
    "shock_half_width_x_where_abs_u_0.5U": "x_{1/2} 半宽 (|u|=0.5U)",
}

rows = []
for q in ref:
    r, g, e = ref[q], got[q], rel[q]
    e_s = f"{e*100:.2f}%" if e is not None else "n/a"
    g_s = f"{g:.6f}" if g is not None else "n/a"
    mark = "PASS" if per_q[q] else "FAIL"
    rows.append(f"| {QNAMES[q]} | {r:.6f} | {g_s} | {e_s} | {mark} |")
table = "\n".join(rows)

md = f"""# SPH-BURGERS-1D-VISCOUS 基准验证（m30779 · R1）——FAIL

**结论（headline）：{ver['headline']}**

## ① 案例介绍（物理背景 / 几何 / 参数）

一维粘性 Burgers 方程 u_t + u u_x = nu·u_xx 的稳态粘性激波剖面，解析解为
tanh 型（Cole-Hopf 变换，Burgers 1948；Whitham《Linear and Nonlinear Waves》
1974 Sec. 4.3）：

    u(x) = -U · tanh(U·x / (2·nu))

该剖面是**标量**平流-扩散方程的精确稳态解：激波中心 u(0)=0，
半宽 x_{{1/2}} = 2·nu·artanh(0.5)/U，远场 u→∓U。本基准检验 SPH 求解器
"平流+粘性算子平衡"能否复现该剖面并随分辨率收敛。

几何：1D-in-2D 薄通道，x∈[-0.2, 0.2]（周期/反射区间），y∈[-H/2, H/2]。

| 参数 | 值 |
|---|---|
| U | {cfg['U']} m/s |
| nu | {cfg['nu']} m²/s |
| rho0 | {cfg['rho0']} kg/m³ |
| c0 | {cfg['c0']} m/s（Ma = U/c0 = 0.05） |
| 域长 L | {cfg['L']} m |
| 通道高 H | {cfg['H']} m |
| dx（本轮） | {cfg['dx']} m（规格阶梯 0.005/0.0025/0.00125） |
| t_end | {cfg['t_end']} s（规格 2.0 s；本轮取 0.03 s 诊断窗） |
| 粒子数 | {run['n_particles']} |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- 求解器：仓内生产 WCSPH（`tensorsph.wcsph.solver`，quintic 核，h=1.3dx，
  Tait EOS γ=7，Morris 粘性项系数 nu，leapfrog KDK，CFL=0.25，
  density_calibration 开，alpha_av=beta_av=0，无重力）。
- 边界：y 向 mirror（自由滑移），x 向反射盒（WCSPH **无周期-x 选项**，
  见 ⑤ 摩擦记录）。
- 初值：精确 tanh 剖面（若求解器精确解 Burgers 方程，剖面应保持不变）。
- 流程：`run.py` 一键复现 → 提取 x 速度剖面（y 向平均）→ 逐量对照
  rel_error=|got-ref|/|ref| → 写 results.json / verdict.json。
- 参考值核对：五个 ref 全部按闭式 tanh 独立复算，与 case.json 完全一致
  （u(0.01)=-tanh(0.5)=-0.462117 等），**参考值无误，未做任何改动**。

## ③ 计算结果（数字表，程序化注入自 results.json）

运行：dx={cfg['dx']}，{run['n_steps']} 步，t={run['t_final']:.4f} s，
墙钟 {run['wall_time_s']:.1f} s，max_speed={run['max_speed']:.2f} m/s
（初值 1.0 m/s 的 {run['max_speed']:.0f} 倍），
max_compression={run['max_compression']:.3f}，L2(u)={run['l2_u']:.3f}
（初值 0.949）。

| 量 | ref | got | rel_error | 判定(≤5%) |
|---|---|---|---|---|
{table}

L2 相对误差（区间 [0, 0.1]）：**{l2_rel*100:.2f}%**（容差 5%）。

## ④ 结果图

SPH 剖面（红虚线）与精确 tanh（黑实线）对比：速度符号在 x>0 一侧整体翻转
（got 为正、ref 为负），剖面完全脱离 tanh 形状；L2(u) 从 0.949 增长到
{run['l2_u']:.2f}，max_speed 放大 {run['max_speed']:.0f} 倍——压力梯度在做功，
这不是标量 Burgers 动力学。

## ⑤ 注意点（坑 / 局限 / 适用范围 / 生态摩擦）

**失败机理（physics_setup 阶段）**：Burgers 方程是标量方程，只有当
(a) 流动严格一维、(b) 压力梯度为零、(c) 无体力时才能从 NS 方程退化得到。
条件 (b) 要求 x 向周期（或无穷）域。WCSPH 只有 dynamic/mirror/none 边界
+ 反射盒，**没有周期-x 边界**：tanh 初值把流体从 x 壁推开 → 近壁密度下降
→ 形成压力梯度 → 流动被加速偏离 Burgers 解（诊断：封闭通道 L2(u)
0.95→3.71@t=0.034；boundary='none' 时 L2(u) 0.95→0.74@t=0.039，
同样远离参考）。两种配置下剖面都不在 tanh 形状上平台化。

**生态摩擦（ECOSYSTEM-GAP）**：生产 WCSPH 缺周期-x 边界，凡需周期-x 的
1D-in-2D 通道基准（本单及后续同类）都无法搭建。`isph_channel` 有周期-x
最小像对搜索但是不可压投影求解器，不适用于可压标量 Burgers 问题。
建议：给 WCSPH 加周期-x 选项（沿 x 最小像对搜索，参照
isph_channel.pair_geometry），或提供专用 1D 标量平流-扩散 SPH 驱动。

**局限**：本轮只跑了 dx=0.005 一档（诊断窗 0.03 s），未跑完整
0.005/0.0025/0.00125 阶梯——因为最粗一档已明确 FAIL 且机理清楚，
更细档只会更贵不会改变结论（honest-FAIL，不烧预算）。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 量 | rel_error | <3%? | <5%(容差)? |
|---|---|---|---|
| u(0) | {rel['u_at_shock_centre_x_0']*100:.2f}% | 是（平凡满足） | 是 |
| u(0.01) | {rel['u_at_x_0.01']*100:.2f}% | **否** | 否 |
| u(0.02) | {rel['u_at_x_0.02']*100:.2f}% | **否** | 否 |
| u(0.05) | {rel['u_at_x_0.05']*100:.2f}% | **否** | 否 |
| x_{{1/2}} | {rel['shock_half_width_x_where_abs_u_0.5U']*100:.2f}% | **否** | 否 |
| L2[0,0.1] | {l2_rel*100:.2f}% | **否** | 否 |

**总判定：FAIL**（4/5 点量 + L2 全部超差，最劣 {rel['shock_half_width_x_where_abs_u_0.5U']*100:.0f}%）。
未改求解器、未改参考值、未放宽容差。下一步：WCSPH 加周期-x 边界后重跑本单。
"""

report = {
    "title": "SPH-BURGERS-1D-VISCOUS 基准验证 m30779 R1：FAIL——WCSPH 无周期-x 边界，压力梯度把流动带离标量 Burgers 解",
    "summary": f"FAIL：4/5 参考量超差（最劣 x_1/2 误差 {rel['shock_half_width_x_where_abs_u_0.5U']*100:.0f}%，L2[0,0.1] {l2_rel*100:.1f}%）。机理：Burgers 是标量方程，需 dp/dx=0（周期-x 域）；WCSPH 无周期-x 边界，封闭通道内压力梯度使 L2(u) 0.95→{run['l2_u']:.2f}、max_speed 放大 {run['max_speed']:.0f} 倍。参考值已独立复算无误。摩擦：ECOSYSTEM-GAP WCSPH 缺周期-x。",
    "scenario_key": "SPH-BURGERS-1D-VISCOUS",
    "mission_id": 30779,
    "tags": ["benchmark", "TensorSPH", "burgers", "shock", "FAIL", "ecosystem-gap"],
    "markdown": md,
    "figures": [{
        "name": "profile_comparison.png",
        "caption": "WCSPH 封闭通道剖面（红虚线，t=0.030 s）vs 精确 tanh（黑实线）；右图 [0,0.1] 放大，圆点=ref、三角=SPH。速度符号翻转，剖面脱离 tanh 形状。",
        "png_base64": png_b64,
    }],
}

with open("/tmp/report_m30779.json", "w") as f:
    json.dump(report, f)
print("report json written, size:", os.path.getsize("/tmp/report_m30779.json"))

# Login
api = os.environ["TENSOR_API_BASE"]
login = urllib.request.Request(
    api + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
raw = json.load(urllib.request.urlopen(login))
tok = raw.get("access_token") or raw.get("token") or ""
print("login ok")

post = urllib.request.Request(
    api + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": f"Bearer {tok}"}, method="POST")
resp = urllib.request.urlopen(post)
print("POST status:", resp.status)
print(resp.read()[:300].decode())
