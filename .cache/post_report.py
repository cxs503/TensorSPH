import json, os, urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
HOST = BASE.rsplit("/api/v1", 1)[0]

def post(path, body, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(HOST + path,
                                 data=json.dumps(body).encode(),
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read().decode())

# login
st, d = post("/api/v1/auth/login",
             {"username": os.environ["TENSOR_AGENT_USER"],
              "password": os.environ["TENSOR_AGENT_PASS"]})
token = d.get("token") or d.get("access_token") or ""
print("login:", st, "token_len", len(token))

# load report
rep = json.loads(open("docs/m31014/report.json").read())
print("report size:", len(json.dumps(rep)), "bytes")
print("figures:", len(rep.get("figures", [])))

# post
st, d = post("/api/v1/tensor/reports", rep, token)
print("POST /tensor/reports:", st)
print(json.dumps(d, ensure_ascii=False)[:400])
