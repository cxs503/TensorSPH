#!/usr/bin/env python3
"""Query Tensor platform API for mission context (m30854)."""
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")


def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main():
    login = req("POST", "/tensor/login", {"username": USER, "password": PASS})
    token = login.get("token", "")
    if not token:
        print("LOGIN_FAIL", json.dumps(login)[:300])
        return
    for path in ("/tensor/missions/30854",):
        d = req("GET", path, token=token)
        print("==", path)
        print(json.dumps(d, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
