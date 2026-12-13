#!/usr/bin/env python3
"""Post the mission report to the Tensor API (credentials from env).

    python benchmarks/SPH-GRESHO-VORTEX/post_report.py
"""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as r:
    token = json.load(r).get("access_token", "")
print("token len:", len(token))

report = json.load(open("/tmp/report.json"))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + token}, method="POST")
with urllib.request.urlopen(req, timeout=60) as r:
    body = r.read().decode()
print("status:", r.status)
print(body[:500])
