#!/usr/bin/env python3
"""m32171: 开工三查 (knowledge_base / negative_knowledge_ledger / oss_solutions)."""
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")

def post(path, body):
    req = urllib.request.Request(
        BASE + "/" + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"error": str(e)}

def get(path, token):
    req = urllib.request.Request(
        BASE + "/" + path, headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"error": str(e)}

login = post("auth/login", {"username": USER, "password": PASS})
token = login.get("access_token") or login.get("token", "")
print("login:", json.dumps(login)[:200])
if not token:
    # try alternate login path
    login = post("tensor/auth/login", {"username": USER, "password": PASS})
    token = login.get("access_token") or login.get("token", "")
    print("login2:", json.dumps(login)[:200])

out = {"token_len": len(token)}
for ep in ["knowledge_base", "negative_knowledge_ledger", "oss_solutions"]:
    r = get(f"{ep}?keywords=TensorSPH", token)
    s = json.dumps(r, ensure_ascii=False)
    out[ep] = s[:1500]
    print(f"=== {ep} ===")
    print(s[:1500])
    print()

with open("docs/m32171/kb_check.json", "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("saved docs/m32171/kb_check.json")
