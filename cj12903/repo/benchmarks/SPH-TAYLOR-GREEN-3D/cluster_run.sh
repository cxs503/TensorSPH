#!/bin/sh
# Run the SPH-TAYLOR-GREEN-3D rungs on a cluster node.
#
#   sh benchmarks/SPH-TAYLOR-GREEN-3D/cluster_run.sh ladder-n32 ladder-n64
#
# Every rung writes its own JSON into benchmarks/SPH-TAYLOR-GREEN-3D/cases/,
# so the rungs can be run on different nodes and merged afterwards with
# ``run.py --merge``.
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
THREADS=${THREADS:-32}
OUT=${OUT:-benchmarks/SPH-TAYLOR-GREEN-3D}
for name in "$@"; do
    echo "=== case $name (threads=$THREADS) ==="
    python3 benchmarks/SPH-TAYLOR-GREEN-3D/run.py --only "$name" \
        --out "$OUT" --threads "$THREADS"
done
echo "=== done ==="
