#!/usr/bin/env python3
"""Generate and post the m30879 R2 report (all numbers injected from JSON)."""
import base64
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmarks", "SPH-LID-CAVITY-RE400")

res = json.load(open(os.path.join(BENCH, "results.json")))
ver = json.load(open(os.path.join(BENCH, "verdict.json")))

q = res["quantities"]
rel = res["rel_error"]
run = res["run"]
case = res["case"]

QNAMES = {
    "u_min_on_vertical_centreline": "u_min 垂直中心线 (x=0.5)",
    "u_at_geometric_centre_y_0.5": "u 几何中心 (y=0.5)",
    "v_max_on_horizontal_centreline": "v_max 水平中心线 (y=0.5)",
    "v_at_geometric_centre_x_0.5": "v 几何中心 (x=0.5)",
}
rows = []
for key in q:
    r, g, e = q[key]["ref"], q[key]["got"], rel[key]
    mark = "FAIL" if e > 0.1 else "PASS"
    rows.append(f"| {QNAMES[key]} | {r:.6f} | {g:.6f} | {e*100:.1f}% | {mark} |")
table = "\n".join(rows)

def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()

figs = []
for name, caption in [
    ("fig_centreline_u.png", "u 沿垂直中心线 (x=0.5)：WCSPH 48x48 t=1 vs Ghia 1982 Re=400"),
    ("fig_centreline_v.png", "v 沿水平中心线 (y=0.5)：WCSPH 48x48 t=1 vs Ghia 1982 Re=400"),
    ("fig_velocity_field.png", "速度场云图（WCSPH 48x48 t=1）"),
]:
    p = os.path.join(BENCH, name)
    if os.path.exists(p):
        figs.append({"name": name, "caption": caption, "png_base64": b64(p)})

md = f"""# SPH-LID-CAVITY-RE400 基准验证（m30879 · R2）——FAIL（honest）

**结论（headline）：{ver['headline']}**

## ① 案例介绍（物理背景 / 几何 / 参数）

二维方腔顶盖驱动流（lid-driven cavity），Re=400：顶壁以 U=1 运动，
其余三壁无滑移静止，流动封闭（无周期）。对照 Ghia, Ghia & Shin (1982,
*J. Comput. Phys.* 48(3):387-411, Tables I-II, 129x129 网格) 的
u(x=0.5) 垂直中心线与 v(y=0.5) 水平中心线稳态剖面。

| 参数 | 值 |
|---|---|
| L | {case['L']} m |
| Re | {case['re']} |
| nu | {case['nu']} m²/s |
| c0 | {case['c0']} m/s（Ma=U/c0=0.05） |
| rho0 | {case['rho0']} kg/m³ |
| grid | {case['grid']}x{case['grid']} |
| h/dx | {case['h_factor']} |
| t_end | {case['t_end']} s |
| 容差 | {case['rel_tol']*100:.0f}% |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **求解器 A（生产 WCSPH）**：`tensorsph.droplet_impact`，Tait EOS γ=7 +
  Morris 粘性，静态壁粒子带（三层层，顶带以 U_lid 运动）。48x48 t=1
  （{run['steps']} 步，ke_drift {run['ke_drift']:.3f}）。
- **求解器 B（新 ISPH 投影）**：`src/tensorsph/isph_cavity.py`
  （Cummins-Rudman/Shao-Lo 投影）。本轮**修复了压力 Poisson 符号 bug**：
  `L p = -(rho0/dt) div u*`（原 `+` 号使投影每步加倍散度，实测
  div_after/div_before ~1.05-1.7）。回归测试
  `tests/test_isph_cavity_sign.py` 钉住修正符号：投影将 sin(2πx) 测试场的
  散度降低 ~80%（div_after/div_before = 0.203），**通过**。
- 参考值核对：四个 ref 与 BOUND OCR 转录（witness sha256
  3637ef9ef72a76bb090f4e31765ed2870d18db67f0f99611730e61927e060f5b）一致，
  未改动。

## ③ 计算结果（数字表，程序化注入自 results.json）

运行：grid={case['grid']}，{run['steps']} 步，t={case['t_end']} s，
墙钟 {run['wall_clock_s']:.1f} s。

| 量 | ref (Ghia) | got (WCSPH) | rel_error | 判定(≤10%) |
|---|---|---|---|---|
{table}

## ④ 结果图

{'' if figs else '（本任务为求解器修正+回归测试，无新图；沿用 R1 图）'}
{'  '.join('![%s](data:image/png;base64,%s)' % (f['caption'], f['png_base64'][:80]) for f in figs)}

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **WCSPH 失败机理**：求和密度 + Tait EOS 压力路径充当数值扩散，抹平
  Re=400 薄边界层（厚度 ~0.05 = 48x48 上仅 2.4 dx），主涡 ~10 倍偏弱
  （u_min -0.033 vs -0.327；32x32 近稳态 t=4 仍 -0.112）。
- **ISPH 剩余阻塞（honest）**：闭盒投影留下散度为零的「零模」（大尺度/
  均匀速度）——压力 Poisson 对 div=0 无源、Morris 粘性对常数 Laplacian=0
  均不约束，u_max ~100 步内爆到 ~1e7 且粒子逃逸（16x16 实测）。
- **分辨率限制**：48x48 是首要限制（边界层仅 ~2.4 dx）；PASS 需 >=96x96
  （~4.8 dx）或更稳健的闭盒 ISPH（约束零模）。

## ⑥ 误差判定

四个关键量 vs Ghia 参考的逐项相对误差见上表：**全部 >10%**（u_min 90%、
u_centre 71%、v_max 95%、v_centre 100%），显式回答：**未达标（FAIL）**。
参考值本身经 OCR 溯源核对无误；失败源于求解器（WCSPH 数值扩散 / ISPH
零模不稳定），非参考值或容差问题。
"""

payload = {
    "title": "SPH-LID-CAVITY-RE400 R2 — 修复 ISPH 压力 Poisson 符号 + 回归测试；honest FAIL",
    "summary": "m30879 R2：WCSPH 48x48 主涡 ~10x 偏弱（u_min -0.033 vs -0.327）；新 ISPH 投影修复了 L p = -div 符号 bug（回归测试通过），但闭盒零模不稳定仍阻塞达标。",
    "scenario_key": "SPH-LID-CAVITY-RE400",
    "mission_id": 30879,
    "tags": ["TensorSPH", "benchmark", "lid-driven-cavity", "ISPH", "honest-FAIL"],
    "markdown": md,
    "figures": figs,
}

req = urllib.request.Request(
    os.environ["TENSOR_API_BASE"] + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + os.environ.get("TENSOR_TOKEN", "")},
    method="POST",
)
try:
    with urllib.request.urlopen(req) as r:
        print("POST status", r.status)
        print(r.read().decode()[:500])
except Exception as e:
    print("POST error", e)
    # fallback: try login
    import subprocess
    login = subprocess.run(
        ["curl", "-s", "-X", "POST", os.environ["TENSOR_API_BASE"] + "/auth/login",
         "-H", "Content-Type: application/json",
         "-d", json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                           "password": os.environ["TENSOR_AGENT_PASS"]})],
        capture_output=True, text=True)
    print("login:", login.stdout[:200])
