import json, os, urllib.request, urllib.parse

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
HOST = BASE.rsplit("/api/v1", 1)[0]

def post(path, body):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

def get(path, token):
    req = urllib.request.Request(HOST + path,
                                 headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

with urllib.request.urlopen(HOST + "/openapi.json", timeout=30) as r:
    spec = json.loads(r.read().decode())
paths = sorted(spec.get("paths", {}).keys())
login_paths = [p for p in paths if "login" in p.lower() or "token" in p.lower()]
print("login candidates:", login_paths)

token = ""
for p in login_paths:
    try:
        d = post(p, {"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]})
        token = d.get("token") or d.get("access_token") or ""
        if token:
            print("login ok via", p, "token_len", len(token))
            break
    except Exception as e:
        print("login fail", p, str(e)[:120])

if not token:
    print("NO TOKEN")
    raise SystemExit(0)

for ep, q in [
    ("/api/v1/knowledge/search", "TensorSPH burgers viscous laplacian"),
    ("/api/v1/tensor/negative-knowledge/search", "TensorSPH burgers"),
    ("/api/v1/tensor/solutions/search", "TensorSPH burgers"),
]:
    try:
        d = get(ep + "?" + urllib.parse.urlencode({"q": q, "limit": "5"}), token)
        print("==", ep)
        print(json.dumps(d, ensure_ascii=False)[:800])
    except Exception as e:
        print("==", ep, "ERR", str(e)[:150])
