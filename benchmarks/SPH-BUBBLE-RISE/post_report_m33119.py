import json
import os
import urllib.request

md = open("benchmarks/SPH-BUBBLE-RISE/report.md").read()
report = {
    "title": "SPH-BUBBLE-RISE R1 (m33119): 2D bubble rise terminal velocity - honest FAIL, two-phase WCSPH unstable at R/dx=10",
    "summary": "FAIL: two-phase WCSPH bubble-rise run diverges (Mach>1 within 1.2e-4 s) at R/dx=10 before any terminal velocity is measurable; reference value 0.128 m/s also fails its own arithmetic check (formula gives 0.181; in-repo Mendelson closure gives 0.407). Fast hand-inverted mixture-CSF implemented and verified identical to library; hydrostatic discrete equilibrium not achieved with current kernel/reference-state combo.",
    "scenario_key": "BENCH-SPH-BUBBLE-RISE",
    "mission_id": 33119,
    "tags": ["TensorSPH", "benchmark", "bubble-rise", "two-phase", "WCSPH", "honest-FAIL"],
    "markdown": md,
    "figures": [],
}

api_base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
passwd = os.environ["TENSOR_AGENT_PASS"]

login = urllib.request.Request(
    api_base + "/auth/login",
    data=json.dumps({"username": user, "password": passwd}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(login) as r:
    token = json.load(r).get("access_token", "")
print("token len:", len(token))

post = urllib.request.Request(
    api_base + "/tensor/reports",
    data=json.dumps(report, ensure_ascii=False).encode(),
    headers={
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(post) as r:
        print("POST status:", r.status)
        print(r.read()[:500].decode())
except urllib.error.HTTPError as e:
    print("POST failed:", e.code, e.read()[:500].decode())
