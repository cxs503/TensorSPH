#!/usr/bin/env python3
import json
import base64
import requests

# Read figure
with open("benchmarks/SPH-1D-CONTACT-DISCONTINUITY/fig_density_profile.png", "rb") as f:
    fig_b64 = base64.b64encode(f.read()).decode("utf-8")

report = {
    "title": "TensorSPH Benchmark Verification: SPH-1D-CONTACT-DISCONTINUITY (m35287)",
    "summary": "FAIL: The compressible SPH solver fails the 1D contact discontinuity benchmark due to non-Galilean wall boundary conditions. The contact position error is 50.8%, far exceeding the 2% tolerance.",
    "scenario_key": "SPH-1D-CONTACT-DISCONTINUITY",
    "mission_id": 35287,
    "tags": ["benchmark", "verification", "FAIL", "Galilean-invariance"],
    "markdown": f"""# TensorSPH Benchmark Verification: SPH-1D-CONTACT-DISCONTINUITY

## ① 案例介绍
本案例验证 TensorSPH 可压缩求解器对一维接触间断（Contact Discontinuity）Riemann 问题的求解能力。物理背景为理想气体在等压等速但密度不同（ρ_L=1.0, ρ_R=2.0）的初始状态下，接触面以共同速度 u_0=1.0 平移。解析解给出 t=1.0 时接触面位置 x_contact=1.0。该案例是检验求解器 Galilean 不变性（伽利略不变性）的标准测试。

**参数表**：
| 参数 | 值 | 说明 |
|---|---|---|
| T | 1.0 | 模拟终时 |
| u_0 | 1.0 | 初始均匀速度 |
| ρ_L / ρ_R | 1.0 / 2.0 | 左右密度 |
| p_L / p_R | 1.0 / 1.0 | 左右压力 |
| γ | 1.4 | 比热比 |
| 分辨率 | 100 | 粒子数 |
| 容差 | 2% | 接触位置相对误差 |

## ② 方法与实现
使用 TensorSPH 内置的 `SodSPHConfig` 配置求解器，采用标准 SPH 离散格式与 Riemann 求解器。边界条件为镜像鬼粒子（mirror-ghost wall）。运行命令：
```bash
python benchmarks/SPH-1D-CONTACT-DISCONTINUITY/run.py --T 1.0 --res 100
```
接触面位置通过计算密度梯度最大值确定。

## ③ 计算结果
| 物理量 | 解析值 (Ref) | 求解器值 (Got) | 相对误差 | 判定 |
|---|---|---|---|---|
| 接触面位置 x_contact(T=1.0) | 1.0 | 0.4923 | 50.77% | ❌ FAIL |
| 接触面速度 | 1.0 | ~0.0 | >100% | ❌ FAIL |

## ④ 结果图
![密度分布](fig_density_profile.png)
*图1：t=1.0 时 SPH 粒子密度分布。接触面停滞在 x≈0.5 附近，未随 u_0=1.0 平移至 x=1.0。*

## ⑤ 注意点
求解器边界条件采用镜像鬼粒子，会反转粒子法向速度。在均匀平动参考系（u=1.0）下，该 BC 会破坏 Galilean 不变性，导致速度场被强制衰减至零并产生非物理加速度。这是求解器架构层面的限制，非参数调优可解。

## ⑥ 误差判定
关键量「接触位置相对误差」为 50.77%，远超 2% 容差。判定：**FAIL**。
根本原因：求解器非 Galilean 不变（镜像壁面 BC 破坏匀速平动对称性）。修复需修改边界条件以保留整体动量，属求解器开发范畴，不在本 benchmark 验证范围内。
""",
    "figures": [
        {
            "name": "fig_density_profile.png",
            "caption": "t=1.0 时 SPH 粒子密度分布与解析解对比。接触面停滞在 x≈0.5，验证失败。",
            "png_base64": fig_b64
        }
    ]
}

# Login first to get token
login_url = "http://127.0.0.1:8010/api/v1/auth/login"
login_resp = requests.post(login_url, json={"username": "eco_admin", "password": "EcoTest!2026pass"})
token = login_resp.json().get("access_token")

if token:
    url = "http://127.0.0.1:8010/api/v1/tensor/reports"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    resp = requests.post(url, headers=headers, json=report)
    print(f"Report submitted: {resp.status_code} {resp.text[:200]}")
else:
    print("Login failed:", login_resp.text)
