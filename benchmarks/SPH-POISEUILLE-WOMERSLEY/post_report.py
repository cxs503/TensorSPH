#!/usr/bin/env python3
"""Publish the m30047 SPH-POISEUILLE-WOMERSLEY report to the tensor platform."""
import json
import os
import urllib.request

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload, token=None):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={**{"Content-Type": "application/json"},
                 **({"Authorization": "Bearer " + token} if token else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


login = post("/auth/login", {"username": USER, "password": PASS})
token = (login.get("access_token") or login.get("token")
         or login.get("data", {}).get("token"))
assert token, "login failed: %s" % list(login.keys())

report = json.load(open("/tmp/report_m30047.json"))
resp = post("/tensor/reports", report, token=token)
print("report posted:", json.dumps(resp)[:500])
