import json
import requests
import os

# Load report
with open('report.json', 'r') as f:
    report = json.load(f)

# Get token
api_base = "http://127.0.0.1:8010/api/v1"
user = "eco_admin"
passwd = "EcoTest!2026pass"

# Login
login_url = f"{api_base}/auth/login"
login_resp = requests.post(login_url, json={"username": user, "password": passwd})
if login_resp.status_code != 200:
    print(f"Login failed: {login_resp.status_code} {login_resp.text}")
    exit(1)
token = login_resp.json().get('access_token')
if not token:
    print("Error: No token in login response.")
    exit(1)

# Post report
report_url = f"{api_base}/tensor/reports"
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
report_resp = requests.post(report_url, json=report, headers=headers)
if report_resp.status_code != 200:
    print(f"Report POST failed: {report_resp.status_code} {report_resp.text}")
    exit(1)

print(f"Report POST successful. ID: {report_resp.json().get('id')}")
