#!/bin/sh
# Publish the SPH-TAYLOR-GREEN-3D report to the platform report API.
#
#   sh benchmarks/SPH-TAYLOR-GREEN-3D/publish_report.sh [payload.json]
#
# The payload is produced by ``make_report.py`` (no number in it is typed by
# hand).  Note the platform rejects report payloads above ~250 kB, so the
# figure is downscaled by ``make_report.py`` before it is inlined.
set -e
cd "$(dirname "$0")/../.."
PAYLOAD=${1:-benchmarks/SPH-TAYLOR-GREEN-3D/report_payload.json}
SIZE=$(wc -c < "$PAYLOAD")
echo "payload: $PAYLOAD ($SIZE bytes)"
if [ "$SIZE" -gt 250000 ]; then
    echo "REFUSING: payload above the 250 kB report limit" >&2
    exit 2
fi
TOKEN=$(curl -s -m 30 -X POST "$TENSOR_API_BASE/auth/login" \
    -H 'Content-Type: application/json' \
    -d "{\"username\":\"$TENSOR_AGENT_USER\",\"password\":\"$TENSOR_AGENT_PASS\"}" \
    | python3 -c "import json,sys; print(json.load(sys.stdin)['access_token'])")
curl -s -m 180 -X POST "$TENSOR_API_BASE/tensor/reports" \
    -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
    -d @"$PAYLOAD"
echo
