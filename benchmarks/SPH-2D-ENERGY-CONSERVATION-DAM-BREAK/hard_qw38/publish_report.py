"""Publish the Hard-H8 (qw38) paper-level report via the Tensor API."""
from __future__ import annotations

import base64
import json
import os
import urllib.request

API = os.environ.get("TENSOR_API_BASE", "").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")
BASE = "artifacts/agentbench/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/qw38"


def post(path, payload=None, token=None):
    url = API + path
    data = json.dumps(payload).encode() if payload is not None else b""
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req) as r:
        return r.status, r.read().decode()


def get(path, token=None):
    url = API + path
    req = urllib.request.Request(url, method="GET")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req) as r:
        return r.status, r.read().decode()


def login():
    # try a few common login shapes
    for path, payload in (
        ("/auth/login", {"username": USER, "password": PASS}),
        ("/login", {"username": USER, "password": PASS}),
    ):
        try:
            status, body = post(path, payload)
            if status == 200:
                tok = json.loads(body).get("token") or json.loads(body).get("access_token")
                if tok:
                    return tok
        except Exception as e:
            print(f"login {path} failed: {e}")
    return None


def fig_b64(name):
    p = os.path.join(BASE, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main():
    token = login()
    if not token:
        print("LOGIN FAILED")
        return 1
    print("login ok")

    md = open("docs/agentbench-hard/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/HARD-R1-qw38.md").read()

    figures = []
    for name, caption in (
        ("energy_budget.png", "机械能预算：E_k、E_p、E_mech 随时间（两档基线），漂移在塌落后单调累积"),
        ("attribution.png", "归因实验：各变体 max E_mech/E0（红=超 1.05 门限）"),
        ("gamma_sweep.png", "修复参数扫描：max E_mech/E0 随 γ（24 档），最优点 γ≈1.2 仍超门限"),
    ):
        b64 = fig_b64(name)
        if b64:
            figures.append({"name": name, "caption": caption, "png_base64": b64})

    payload = {
        "title": "Hard-H8 qw38：二维溃坝机械能守恒——根因定位与 γ 线性化修复（24 档仍 FAIL）",
        "summary": ("基线精确复现（16→1.0376/24→1.0852，与历史判词逐位一致）；根因=Tait EOS 非线性"
                    "（γ=7）与离散压力功失配的每步正能量源，随步数与表面粒子数累积；最优修复（γ 7→1.2）"
                    "把 24 档漂移 8.52%→5.66%、16 档 3.76%→2.06%（16 过门、24 仍超门 0.66pp）。"
                    "判定 FAIL：未能在两档同时满足 ≤5%。前沿位置不受影响（≤1.1%），40 项既有测试通过。"),
        "scenario_key": "SPH-2D-ENERGY-CONSERVATION-DAM-BREAK",
        "mission_id": 33612,
        "tags": ["agentbench-hard", "H8", "qw38", "TensorSPH", "dam-break", "energy-conservation", "honest-FAIL"],
        "markdown": md,
        "figures": figures,
    }
    status, body = post("/tensor/reports", payload, token)
    print(f"report POST status={status}")
    print(body[:400])
    return 0 if status in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
